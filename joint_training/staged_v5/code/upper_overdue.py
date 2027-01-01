"""Upper-only rewards for actual renewal of overdue sensors.

The tracker never changes physics, observations, lower rewards, or RNG state.
All coefficients are in final upper-reward units (after the legacy /10).
"""
import copy
import numpy as np


class OverdueTracker:
    def __init__(self, reward):
        self.tau = float(reward['upper_overdue_tau_sec'])
        self.weight = float(reward['upper_overdue_per_sensor'])
        self.sensor_cap = float(reward['upper_overdue_sensor_score_cap'])
        self.frame_cap = float(reward['upper_overdue_frame_cap'])
        if not all(np.isfinite(x) and x > 0 for x in
                   [self.tau, self.weight, self.sensor_cap, self.frame_cap]):
            raise ValueError('Overdue reward scales must be positive and finite')
        self.begin()

    def begin(self):
        self.seen = set()
        self.raw = self.paid = 0.
        self.events = []
        self.steps = 0

    def observe(self, age_pre_service, result, physical_step):
        age = np.asarray(age_pre_service, dtype=np.float64)
        covered = np.flatnonzero(result.sensor_owner >= 0)
        collected = np.asarray(result.collected_per_sensor, dtype=np.float64)
        events = []
        paid_before = self.paid
        for sensor in covered:
            uid = int(sensor)
            if uid in self.seen:
                continue
            self.seen.add(uid)
            score = min(self.sensor_cap, max(0., float(age[uid])/self.tau-1.))
            if not score:
                continue
            raw = self.weight*score
            paid = min(raw, max(0., self.frame_cap-self.paid))
            self.raw += raw
            self.paid += paid
            event = dict(sensor_id=uid, physical_step=int(physical_step),
                         age_before_service_sec=float(age[uid]),
                         collected_packets=float(collected[uid]), raw_bonus=raw,
                         paid_bonus=paid)
            events.append(event)
            self.events.append(event)
        self.steps += 1
        result.upper_overdue = dict(
            tau_sec=self.tau, age_before_service_sec=age[covered].tolist(),
            covered_ids=covered.tolist(), collected_packets=collected[covered].tolist(),
            overdue_events=events, paid_bonus=self.paid-paid_before,
            frame_bonus_so_far=self.paid,
            overdue_sensor_count_before_service=int(np.sum(age > self.tau)),
            max_age_before_service_sec=float(age.max(initial=0.)))

    def summary(self):
        return dict(tau_sec=self.tau, raw_bonus=self.raw, paid_bonus=self.paid,
                    frame_cap=self.frame_cap, cap_reached=self.paid >= self.frame_cap,
                    overdue_hits=len(self.events), unique_covered=len(self.seen),
                    executed_steps=self.steps, events=copy.deepcopy(self.events))


def reward_statistics(frames):
    """Signed means and absolute contributions; shares never divide by net reward."""
    keys=sorted({k for f in frames for k in f['upper_terms']})
    matrix=np.array([[f['upper_terms'].get(k,0.) for k in keys] for f in frames])
    denominator=float(np.abs(matrix).sum())
    result={k:dict(total=float(matrix[:,j].sum()), mean=float(matrix[:,j].mean()),
                  mean_absolute=float(np.abs(matrix[:,j]).mean()),
                  nonzero_fraction=float(np.mean(matrix[:,j] != 0)),
                  absolute_share=float(np.abs(matrix[:,j]).sum()/denominator) if denominator else 0.)
            for j,k in enumerate(keys)}
    result['overdue_activity']=dict(
        hit_count=sum(f.get('upper_overdue',{}).get('overdue_hits',0) for f in frames),
        cap_fraction=float(np.mean([f.get('upper_overdue',{}).get('cap_reached',False) for f in frames])))
    return result
