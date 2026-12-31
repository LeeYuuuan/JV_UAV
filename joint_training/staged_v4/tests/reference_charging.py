# src/env/charging_env.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import os
import numpy as np

LowLevelZoo = object  # Test-only annotation dependency
MultiCollectRunner = object  # Fixed-energy tests never invoke a runner


SERVING = 0
WAITING = 1
CHARGING = 2
DEAD = 3


class ChargingUAV:
    def __init__(self, battery_frac: float):
        self.battery = float(battery_frac)
        self.status = SERVING
        self.want_leave_next = False
        self.full_pending = False


@dataclass
class EnergyModelConfig:
    # ---------- basic (existing) ----------
    P_hover: float = 326.0
    P_horiz: float = 257.0
    v_horiz: float = 10.0  # m/s (or "world units/s" consistent with your env scale)
    battery_capacity_Wh: float = 125.0
    airship_pos: Tuple[float, float] = (200.0, 200.0)

    # ---------- new: altitude-aware return ----------
    # return path is slanted between UAV altitude and airship altitude
    airship_alt: float = 50.0
    uav_alt: float = 0.0

    # optional: if you want to treat climb as higher power than cruise
    # (if None, return uses P_horiz)
    P_climb: Optional[float] = None

    # lookup table for return energy fraction vs horizontal distance
    # recommended location: code/checkpoints/energy_tables/return_energy_table.npz
    return_table_path: str = "code/checkpoints/energy_tables/return_energy_table.npz"


class ReturnEnergyTable:
    """
    1D lookup table:
      input:  horizontal distance d_xy
      output: return_energy_frac (fraction of battery)
    Stored as npz with fields:
      - dist: (N,) float32, meters (or world units)
      - frac: (N,) float32, battery fraction
      - meta: dict-like stored as np.object_ (optional)
    """

    def __init__(self, path: str):
        self.path = path
        self.dist = None
        self.frac = None
        self.meta = {}

        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"ReturnEnergyTable not found: {self.path}\n"
                f"Please run code/tools/gen_return_energy_table.py to generate it."
            )

        data = np.load(self.path, allow_pickle=True)
        self.dist = np.asarray(data["dist"], dtype=np.float32)
        self.frac = np.asarray(data["frac"], dtype=np.float32)
        if "meta" in data:
            try:
                self.meta = dict(data["meta"].item())
            except Exception:
                self.meta = {}

        if self.dist.ndim != 1 or self.frac.ndim != 1 or self.dist.shape[0] != self.frac.shape[0]:
            raise ValueError(f"Bad table format in {self.path}: dist/frac must be 1D with same length.")

        # ensure sorted
        order = np.argsort(self.dist)
        self.dist = self.dist[order]
        self.frac = self.frac[order]

    def query(self, d_xy: float) -> float:
        d = float(max(d_xy, 0.0))
        if d <= float(self.dist[0]):
            return float(self.frac[0])
        if d >= float(self.dist[-1]):
            return float(self.frac[-1])

        # linear interpolation
        return float(np.interp(d, self.dist, self.frac))


class EnergyModel:
    """
    Energy model:
      (1) outbound from airship: horizontal approximation (P_horiz, v_horiz), no altitude cost
      (2) hovering/moving inside serving block: same as before (P_hover vs P_horiz per segment)
      (3) return to airship: altitude-aware slanted flight, via lookup table (recommended)
    """

    def __init__(self, cfg: EnergyModelConfig):
        self.cfg = cfg
        self._return_table: Optional[ReturnEnergyTable] = None

        # lazy-load table; only load if file exists (so unit tests can run)
        if isinstance(cfg.return_table_path, str) and len(cfg.return_table_path) > 0:
            if os.path.exists(cfg.return_table_path):
                self._return_table = ReturnEnergyTable(cfg.return_table_path)

    # ---------- (2) block energy (existing behavior) ----------
    def block_energy_frac(self, traj_xy: np.ndarray, dt_min: float, block_steps: int) -> float:
        traj_xy = np.asarray(traj_xy, dtype=np.float32)
        if traj_xy.shape[0] < 2:
            return 0.0

        dt_h = (dt_min / 60.0) / float(block_steps)
        E_Wh = 0.0

        for t in range(1, traj_xy.shape[0]):
            d = float(np.linalg.norm(traj_xy[t] - traj_xy[t - 1]))
            P = float(self.cfg.P_horiz) if d > 1e-6 else float(self.cfg.P_hover)
            E_Wh += P * dt_h

        return float(E_Wh / float(self.cfg.battery_capacity_Wh))

    # ---------- (1) outbound energy: horizontal approximation ----------
    def outbound_energy_frac(self, start_pos_xy: np.ndarray) -> float:
        """
        From airship to start_pos_xy, horizontal approximation only.
        """
        start_pos_xy = np.asarray(start_pos_xy, dtype=np.float32).reshape(2)
        air = np.asarray(self.cfg.airship_pos, dtype=np.float32).reshape(2)

        dist = float(np.linalg.norm(start_pos_xy - air))
        if dist <= 1e-6:
            return 0.0

        t_h = (dist / float(self.cfg.v_horiz)) / 3600.0
        E_Wh = float(self.cfg.P_horiz) * t_h
        return float(E_Wh / float(self.cfg.battery_capacity_Wh))

    # ---------- (3) return energy: altitude-aware via table ----------
    def return_energy_frac(self, pos_xy: np.ndarray) -> float:
        """
        From pos_xy back to airship, altitude-aware slanted flight.
        We lookup energy fraction by horizontal distance d_xy in a precomputed table.
        """
        pos_xy = np.asarray(pos_xy, dtype=np.float32).reshape(2)
        air = np.asarray(self.cfg.airship_pos, dtype=np.float32).reshape(2)
        d_xy = float(np.linalg.norm(pos_xy - air))

        if d_xy <= 1e-6:
            return 0.0

        if self._return_table is None:
            # fallback (still altitude-aware but computed on-the-fly)
            return self._return_energy_frac_analytic(d_xy)

        return self._return_table.query(d_xy)

    def _return_energy_frac_analytic(self, d_xy: float) -> float:
        """
        Analytic fallback: slanted path length uses altitude difference; power uses P_horiz (or P_climb if provided and climbing).
        """
        dh = float(self.cfg.airship_alt) - float(self.cfg.uav_alt)
        d_3d = float(np.sqrt(d_xy * d_xy + dh * dh))

        v = float(self.cfg.v_horiz)
        t_h = (d_3d / v) / 3600.0

        # optional: treat climb as higher power if dh>0
        if dh > 0.0 and self.cfg.P_climb is not None:
            P = float(self.cfg.P_climb)
        else:
            P = float(self.cfg.P_horiz)

        E_Wh = P * t_h
        return float(E_Wh / float(self.cfg.battery_capacity_Wh))


class ChargingEnvMultiFIFO:
    """
    Upper-level charging env (for MAPPO).

    - n_uav UAVs (2..6)
    - charging slots + FIFO waiting queue
    - Each env step runs a low-level collect block via MultiCollectRunner.run_block(...)
    """

    def __init__(
        self,
        n_uav: int,
        zoo: LowLevelZoo | None,
        energy_model: EnergyModel,
        episode_len_steps: int = 100,
        timestep_min: float = 10.0,
        block_steps: int = 10,
        max_slots: int = 2,
        max_wait: int = 2,
        end_if_any_dead: bool = True,
        lambda_priority: float = 2.0,
        lambda_buf: float = 0.50,
        dead_penalty: float = 20.0,
        fixed_serving_energy: float | None = None,
        fixed_backlog_by_serving: Dict[int, float] | None = None,
    ):
        self.n_uav = int(n_uav)
        self.zoo = zoo
        self.fixed_serving_energy = fixed_serving_energy
        self.fixed_backlog_by_serving = fixed_backlog_by_serving
        if fixed_serving_energy is None and zoo is None:
            raise ValueError("A lower policy or a fixed serving energy is required")
        if fixed_serving_energy is not None:
            if not np.isfinite(fixed_serving_energy) or not 0 < fixed_serving_energy <= 1:
                raise ValueError("Fixed serving energy must be in (0, 1]")
            if fixed_backlog_by_serving is None or any(
                n not in fixed_backlog_by_serving for n in range(2, n_uav + 1)
            ):
                raise ValueError("Fixed backlog requires a value for each serving count from 2 to n_uav")
        self.energy_model = energy_model

        self.episode_len = int(episode_len_steps)
        self.dt_min = float(timestep_min)
        self.block_steps = int(block_steps)

        self.max_slots = int(max_slots)
        self.max_wait = int(max_wait)
        self.end_if_any_dead = bool(end_if_any_dead)

        self.lambda_priority = float(lambda_priority)
        self.lambda_buf = float(lambda_buf)
        self.dead_penalty = float(dead_penalty)

        # backlog normalize + clip
        self.buf_ref = 800.0
        self.buf_clip = 3 * self.buf_ref

        # runtime
        self.t = 0
        self.uavs: List[ChargingUAV] = []
        self.wait_queue: List[int] = []
        self.history: Dict[str, List] = {}
        self.traces: List[List[Tuple[float, float]]] = []

        # return energy (SOC) to pay when a UAV enters CHARGING
        self.pending_return_energy = np.zeros(self.n_uav, dtype=np.float32)

        # outbound energy to pay when a UAV leaves airship (CHARGING/WAITING -> SERVING)
        self.pending_outbound_energy = np.zeros(self.n_uav, dtype=np.float32)

        self.runner: Optional[MultiCollectRunner] = None

    # ---------- helpers ----------
    def _free_slots(self) -> int:
        return self.max_slots - sum(1 for u in self.uavs if u.status == CHARGING)

    def _fill_slots_from_queue(self) -> None:
        while self._free_slots() > 0 and len(self.wait_queue) > 0:
            idx = self.wait_queue.pop(0)
            u = self.uavs[idx]
            if u.status == WAITING:
                u.status = CHARGING

    def _snapshot_battery(self) -> List[float]:
        return [float(u.battery) for u in self.uavs]

    def _snapshot_status(self) -> List[int]:
        return [int(u.status) for u in self.uavs]

    def _check_done(self) -> bool:
        if self.t >= self.episode_len:
            return True
        if self.end_if_any_dead:
            return any(u.status == DEAD for u in self.uavs)
        # return all(u.status == DEAD for u in self.uavs)
        return False

    # ---------- obs ----------
    def _obs_agent_i(self, idx: int) -> np.ndarray:
        u = self.uavs[idx]
        onehot = np.zeros(4, dtype=np.float32)
        onehot[u.status] = 1.0

        n_chg = sum(1 for uu in self.uavs if uu.status == CHARGING)
        q_len = len(self.wait_queue)
        slots_r = n_chg / float(self.max_slots) if self.max_slots > 0 else 0.0
        q_r = q_len / float(self.max_wait) if self.max_wait > 0 else 0.0
        id_norm = idx / float(self.n_uav - 1) if self.n_uav > 1 else 0.0

        all_batt = [uu.battery for uu in self.uavs]

        return np.array([u.battery, *onehot, slots_r, q_r, id_norm, *all_batt], dtype=np.float32)

    def _obs_global(self) -> np.ndarray:
        feat: List[float] = []
        for u in self.uavs:
            onehot = np.zeros(4, dtype=np.float32)
            onehot[u.status] = 1.0
            feat.extend([u.battery, *onehot])

        n_chg = sum(1 for uu in self.uavs if uu.status == CHARGING)
        q_len = len(self.wait_queue)
        slots_r = n_chg / float(self.max_slots) if self.max_slots > 0 else 0.0
        q_r = q_len / float(self.max_wait) if self.max_wait > 0 else 0.0
        feat.extend([slots_r, q_r])
        return np.array(feat, dtype=np.float32)

    def get_obs_all(self) -> Dict[str, np.ndarray]:
        actor_obs = np.stack([self._obs_agent_i(i) for i in range(self.n_uav)], axis=0)
        critic_obs = self._obs_global()
        return {"actor_obs": actor_obs.astype(np.float32), "critic_obs": critic_obs.astype(np.float32)}

    # ---------- reward ----------
    def _calc_reward(self, buf_metric: float) -> float:
        num_serving = sum(1 for u in self.uavs if u.status == SERVING)
        num_dead = sum(1 for u in self.uavs if u.status == DEAD)
        num_waiting = sum(1 for u in self.uavs if u.status == WAITING)
        num_charging = sum(1 for u in self.uavs if u.status == CHARGING)
        
        # base = 3.0 * num_serving - 15.0 * num_dead
        # base = 5.0 * num_serving - 1.0 * num_charging - 1.0 * num_waiting - 100.0 * num_dead # -18.0/ 20/ 25/ 21
        # base = 5.0 * num_serving - 1.0 * num_charging - 1.0 * num_waiting - 6.0 * num_dead # -18.0/ 20/ 25/ 21
        base = 5.0 * num_serving + getattr(self, "cw_reward", 0.5) * num_charging + getattr(self, "cw_reward", 0.5) * num_waiting - self.dead_penalty * num_dead
        # priority: lowest-k batteries should be WAITING/CHARGING
        k = min(1, self.n_uav)
        batteries = np.array([u.battery for u in self.uavs], dtype=np.float32)
        lowest_idx = np.argsort(batteries)[:k]

        priority_count = 0
        for idx in lowest_idx:
            s = self.uavs[idx].status
            if s in (WAITING, CHARGING):
                priority_count += 1

        priority_ratio = priority_count / float(k)
        priority_term = self.lambda_priority * priority_ratio
        priority_term = 0.0
        # backlog term
        buf_raw = float(buf_metric)
        buf_clipped = min(buf_raw, self.buf_clip)
        buf_norm = buf_clipped / self.buf_ref
        buf_term = -self.lambda_buf * buf_norm
        reward = base + buf_term
        # reward = base + priority_term + buf_term
        # reward = 300.0 - buf_term
        reward = reward / 10.0

        if "reward_base" not in self.history:
            self.history["reward_base"] = []
            self.history["reward_priority"] = []
            self.history["reward_buf"] = []
        self.history["reward_base"].append(float(base))
        self.history["reward_priority"].append(float(priority_term))
        self.history["reward_buf"].append(float(buf_term))

        return float(reward)

    # ---------- gym-like API ----------
    def reset(self) -> Dict[str, np.ndarray]:
        self.t = 0
        self.wait_queue = []
        self.uavs = [ChargingUAV(battery_frac=1.0) for _ in range(self.n_uav)]

        # new runner per episode (simple + safe)
        if self.fixed_serving_energy is None:
            self.runner = MultiCollectRunner(zoo=self.zoo, total_n_uavs=self.n_uav)
            self.runner.reset_episode()

        self.history = {
            "battery": [self._snapshot_battery()],
            "status": [self._snapshot_status()],
            "buf_metric": [],
        }
        self.traces = [[(0.0, u.battery)] for u in self.uavs]
        self.pending_return_energy[:] = 0.0
        self.pending_outbound_energy[:] = 0.0

        return self.get_obs_all()

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, dtype=int)
        assert actions.shape == (self.n_uav,)
        assert len(self.uavs) == self.n_uav, "Call reset() first."

        prev_status = self._snapshot_status()

        # binary actions:
        #   0 -> want_charge
        #   1 -> want_leave / not charge
        want_charge = (actions == 0)
        want_leave = (actions == 1)

        # 1) CHARGING: leaving intent
        for i, u in enumerate(self.uavs):
            if u.status == CHARGING and want_leave[i]:
                u.want_leave_next = True

        # 2) release if full or want_leave_next
        for u in self.uavs:
            if u.status == CHARGING and (u.full_pending or u.want_leave_next):
                u.status = SERVING
                u.full_pending = False
                u.want_leave_next = False

        # 3) WAITING wants leave -> SERVING
        for i, u in enumerate(self.uavs):
            if u.status == WAITING and want_leave[i]:
                u.status = SERVING
        self.wait_queue = [idx for idx in self.wait_queue if self.uavs[idx].status == WAITING]

        # 4) fill charging slots from queue
        self._fill_slots_from_queue()

        # 5) new charge requests from SERVING
        free_slots = self._free_slots()
        for i, u in enumerate(self.uavs):
            if u.status != SERVING or not want_charge[i]:
                continue
            if free_slots > 0:
                u.status = CHARGING
                free_slots -= 1
            else:
                if len(self.wait_queue) < self.max_wait:
                    u.status = WAITING
                    self.wait_queue.append(i)

        allocated_status = self._snapshot_status().copy()

        # 6) newly entered CHARGING pays return energy (computed from last block)
        for i, (u, old_s) in enumerate(zip(self.uavs, prev_status)):
            if old_s != CHARGING and u.status == CHARGING:
                dE = float(self.pending_return_energy[i])
                if dE > 0.0:
                    u.battery -= dE
                    if u.battery <= 0.0:
                        u.battery = 0.0
                        u.status = DEAD

        # 7) run low-level block for SERVING UAVs
        serving_indices = [i for i, u in enumerate(self.uavs) if u.status == SERVING]

        block_energy_all = np.zeros(self.n_uav, dtype=np.float32)
        self.pending_return_energy[:] = 0.0
        self.pending_outbound_energy[:] = 0.0

        if self.fixed_serving_energy is not None:
            block_energy_all[serving_indices] = self.fixed_serving_energy
            buf_metric = self.fixed_backlog_by_serving.get(len(serving_indices), self.buf_clip)
        elif len(serving_indices) >= 2:
            assert self.runner is not None
            n_serv = len(serving_indices)
            block_res = self.runner.run_block(
                n_serving=n_serv,
                serving_indices=serving_indices,
                block_steps=self.block_steps,
                deterministic=True,
                return_every=10,
            )

            buf_metric = float(block_res.avg_max_before)
            traj_local = block_res.info["traj_local"]  # list of (T+1,2)

            # compute energies for local UAVs
            block_energy_local = np.zeros(n_serv, dtype=np.float32)
            return_energy_local = np.zeros(n_serv, dtype=np.float32)
            outbound_energy_local = np.zeros(n_serv, dtype=np.float32)

            for j in range(n_serv):
                # (2) serving block energy
                block_energy_local[j] = self.energy_model.block_energy_frac(
                    traj_xy=traj_local[j],
                    dt_min=self.dt_min,
                    block_steps=self.block_steps,
                )

                # (3) return energy: altitude-aware (via table)
                end_pos = traj_local[j][-1]
                return_energy_local[j] = self.energy_model.return_energy_frac(end_pos)

                # (1) outbound: only if this UAV just left airship this step
                global_i = serving_indices[j]
                if prev_status[global_i] in (CHARGING, WAITING):
                    # Use the start pos of this block as the "arrival to serving region".
                    # Outbound from airship to that start is approximated as horizontal flight.
                    start_pos = traj_local[j][0]
                    outbound_energy_local[j] = self.energy_model.outbound_energy_frac(start_pos)

            # map back to global
            for local_i, global_i in enumerate(serving_indices):
                block_energy_all[global_i] = block_energy_local[local_i]
                self.pending_return_energy[global_i] = return_energy_local[local_i]
                self.pending_outbound_energy[global_i] = outbound_energy_local[local_i]

        else:
            # cannot run low-level with <2 UAVs (zoo supports 2..6)
            buf_metric = float(self.buf_clip)

        # 7.5) pay outbound energy immediately (after we know the start pos)
        for i, (u, old_s) in enumerate(zip(self.uavs, prev_status)):
            if u.status == SERVING and old_s in (CHARGING, WAITING):
                dE = float(self.pending_outbound_energy[i])
                if dE > 0.0:
                    u.battery -= dE
                    if u.battery <= 0.0:
                        u.battery = 0.0
                        u.status = DEAD

        # 7.6) deduct block energy for SERVING
        for i, u in enumerate(self.uavs):
            if u.status == SERVING:
                dE = float(block_energy_all[i])
                if dE > 0.0:
                    u.battery -= dE
                    if u.battery <= 0.0:
                        u.battery = 0.0
                        u.status = DEAD

        # 8) charging power
        n_chg = sum(1 for u in self.uavs if u.status == CHARGING)
        if n_chg == 1:
            P_chg = 600.0
        elif n_chg >= 2:
            P_chg = 500.0
        else:
            P_chg = 0.0

        if P_chg > 0.0:
            dE_frac = (P_chg * (self.dt_min / 60.0)) / float(self.energy_model.cfg.battery_capacity_Wh)
            for u in self.uavs:
                if u.status == CHARGING:
                    u.battery += dE_frac
                    if u.battery >= 1.0:
                        u.battery = 1.0
                        u.full_pending = True

        # 9) log & return
        self.t += 1
        self.history["battery"].append(self._snapshot_battery())
        self.history["status"].append(self._snapshot_status())
        self.history["buf_metric"].append(float(buf_metric))

        for i, u in enumerate(self.uavs):
            self.traces[i].append((float(self.t), float(u.battery)))

        reward = self._calc_reward(buf_metric)
        done = self._check_done()
        obs = self.get_obs_all()

        # keep info minimal; plotting uses env.history
        info = {"buf_metric": float(buf_metric), "allocated_status": list(allocated_status)}
        return obs, float(reward), bool(done), info
