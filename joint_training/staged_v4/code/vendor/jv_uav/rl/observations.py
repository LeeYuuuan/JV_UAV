"""Policy input transforms; physical state and replay stay in raw units."""
from __future__ import annotations

import numpy as np


class RunningMeanStd:
    """A single cumulative distribution shared by all sensor last-visit values."""

    def __init__(self, clip=10.0, min_std=1.0):
        self.count = 0
        self.mean = 0.0
        self.var = 1.0
        self.clip = float(clip)
        self.min_std = float(min_std)
        self.training = True

    def update(self, values):
        if not self.training:
            return
        x = np.asarray(values, dtype=np.float64).ravel()
        if not x.size:
            return
        if not np.isfinite(x).all():
            raise ValueError("non-finite observation")
        n, mean, var = x.size, float(x.mean()), float(x.var())
        if self.count == 0:
            self.count, self.mean, self.var = n, mean, var
            return
        total = self.count + n
        delta = mean - self.mean
        m2 = self.var * self.count + var * n + delta * delta * self.count * n / total
        self.mean += delta * n / total
        self.var = max(m2 / total, 0.0)
        self.count = total

    def normalize(self, values):
        scale = max(np.sqrt(self.var), self.min_std)
        return np.clip((np.asarray(values) - self.mean) / scale, -self.clip, self.clip).astype(np.float32)

    def state_dict(self):
        return dict(vars(self))

    def load_state_dict(self, state):
        self.__dict__.update(state)


def copy_lower(obs):
    return {key: np.asarray(value).copy() for key, value in obs.items()}


def lower_arrays(obs, rms, world_size, fleet_size=None):
    features = obs["active_uav_features"].copy()
    features[:, :2] /= world_size
    if fleet_size is not None:
        ids = np.asarray(obs["active_uav_ids"])
        if fleet_size <= 0 or np.any(ids < 0) or np.any(ids >= fleet_size):
            raise ValueError("active UAV IDs must belong to the configured fleet")
        identity = ids.astype(np.float32)[:, None] / max(fleet_size - 1, 1)
        features = np.concatenate([features, identity], axis=1)
    return rms.normalize(obs["sensor_last_visit_sec"]), features


def collection_age_features(scene):
    """N x 2 observable ages: current footprint and one-low-step reachable footprint.

    No true sensor backlog, future arrivals, or future UAV positions are read.
    log1p provides a fixed monotone scale without a clipping plateau.
    """
    radius = float(scene.cfg['uavs']['coverage_radius_m'])
    distances = np.linalg.norm(scene.uav_pos[:, None, :] - scene.sensor_pos[None, :, :], axis=-1)
    age = np.maximum(np.asarray(scene.sensor_last_visit_sec, dtype=np.float64), 0.)
    scale = float(scene.cfg['reward']['upper_feature_age_scale_sec'])
    if not np.isfinite(scale) or scale <= 0: raise ValueError('invalid local age scale')
    columns = [np.max(np.where(distances <= r, age[None, :], 0.), axis=1)
               for r in (radius, radius + scene.max_move_distance_m)]
    return np.log1p(np.column_stack(columns) / scale).astype(np.float32)


def upper_observation(scene, energy, mode="arrival_soc"):
    """Upper SOC modes with fixed identity, status and occupancy feature positions."""
    if mode not in ("arrival_soc", "current_soc_return_time", "current_soc_return_soc"):
        raise ValueError("unknown upper observation mode")
    n = scene.num_uavs
    status = np.eye(4, dtype=np.float32)[scene.uav_status]
    occupancy = np.asarray([
        len(scene.charging_ids()) / max(int(scene.cfg["zones"]["charging_slots"]), 1),
        len(scene.waiting_ids()) / max(int(scene.cfg["zones"]["waiting_slots"]), 1),
    ], dtype=np.float32)
    trip = energy.return_trip(scene.uav_pos, scene.airship_pos)
    if mode in ("arrival_soc", "current_soc_return_soc"):
        cost = trip.energy_frac.copy()
        cost[np.isin(scene.uav_status, [1, 2])] = 0.0
        soc = (scene.uav_battery - cost if mode == "arrival_soc" else scene.uav_battery.copy())
        # Preserve the legacy arrival margin; the new mode keeps current SOC separate.
        actor = np.concatenate([np.broadcast_to(soc, (n, n)), np.eye(n), status,
                                np.broadcast_to(occupancy, (n, 2))], axis=1).astype(np.float32)
        critic = np.concatenate([np.column_stack([soc, status]).ravel(), occupancy]).astype(np.float32)
        if mode == "current_soc_return_soc":
            actor = np.concatenate([actor, np.broadcast_to(cost, (n, n))], axis=1).astype(np.float32)
            critic = np.concatenate([critic, cost]).astype(np.float32)
        if scene.cfg['reward'].get('upper_collection_features', False):
            if mode != 'current_soc_return_soc': raise ValueError('collection features require current SOC + return SOC')
            local = collection_age_features(scene).ravel()
            actor = np.concatenate([actor, np.broadcast_to(local, (n, local.size))], axis=1)
            critic = np.concatenate([critic, local])
        return {"actor": actor, "critic": critic}
    times = trip.time_sec.copy()
    times[np.isin(scene.uav_status, [1, 2])] = 0.0
    times /= scene.low_step_sec * scene.low_steps_per_frame
    actor = np.concatenate([
        np.broadcast_to(scene.uav_battery, (n, n)), np.eye(n), status,
        np.broadcast_to(occupancy, (n, 2)), times[:, None],
    ], axis=1).astype(np.float32)
    critic = np.concatenate([
        np.column_stack([scene.uav_battery, status, times]).ravel(), occupancy,
    ]).astype(np.float32)
    return {"actor": actor, "critic": critic}
