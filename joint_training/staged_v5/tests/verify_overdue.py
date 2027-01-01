from pathlib import Path
from types import SimpleNamespace
import copy, json, sys, tempfile
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code/vendor')]
from upper_overdue import OverdueTracker, reward_statistics
from combined import JointEnvironment


def fake(ids,n=150):
    owner=np.full(n,-1);owner[ids]=0
    volume=np.zeros(n);volume[ids]=50
    return SimpleNamespace(sensor_owner=owner,collected_per_sensor=volume)


def main():
    w=yaml.safe_load((ROOT/'configs/environment.yaml').read_text())
    lower=yaml.safe_load((ROOT/'configs/lower.yaml').read_text())
    reward=w['reward'];tracker=OverdueTracker(reward);checks=[]
    ages=np.zeros(150);ages[:4]=[2400,3600,4800,7200]
    result=fake([0,1,2,3]);tracker.observe(ages,result,1)
    assert np.isclose(tracker.paid,1.75)
    assert np.allclose([e['paid_bonus'] for e in tracker.events],[.25,.5,1])
    tracker.observe(ages,fake([0,1,2,3]),2);assert np.isclose(tracker.paid,1.75)
    tracker.observe(np.full(150,1e9),fake(list(range(4,30))),3)
    assert tracker.paid==3 and tracker.raw>3
    checks.append('threshold, linear slope, per-sensor cap, frame cap, same-frame dedup')
    tracker.begin();tracker.observe(np.full(150,60),fake([0,1]),11)
    assert tracker.paid==0 and not tracker.events
    checks.append('a newly cleared sensor cannot earn another overdue bonus at the next frame')

    e=JointEnvironment(w,lower);e.reset()
    # All six UAVs cover the same sensors: actual union must count each once.
    e.scene.sensor_pos[:]=e.scene.airship_pos
    e.scene.sensor_last_visit_sec[:]=4740  # +60 -> 4800 at actual collection.
    ages_before=e.scene.sensor_last_visit_sec.copy()
    _,r,term,trunc,info=e.step(np.zeros(6,int))
    steps=info['low_frame'].steps;d=info['upper_overdue']
    assert len(steps)==10 and not term and not trunc
    assert d['overdue_hits']==150 and d['raw_bonus']==75 and d['paid_bonus']==3
    assert all(event['age_before_service_sec']==4800 for event in d['events'])
    assert sum(s.upper_overdue['paid_bonus'] for s in steps)==3
    assert all('overdue_renewal' not in s.reward_terms for s in steps)
    assert info['reward_terms']['overdue_renewal']==3
    assert np.isclose(r,sum(info['reward_terms'].values()))
    assert all(np.isclose(s.reward,sum(s.reward_terms.values())) for s in steps)
    assert np.all(e.scene.sensor_last_visit_sec==0)
    _,r2,_,_,info2=e.step(np.zeros(6,int))
    assert info2['upper_overdue']['paid_bonus']==0
    assert info2['upper_overdue']['overdue_hits']==0
    checks.append('actual physics: ages sampled after arrival before clear; six-UAV overlap dedup; no /10 dilution; lower reward untouched')

    # Distinct 4-step terminal frame: no division by 10 and no lost last-step bonus.
    e=JointEnvironment(w,lower);e.reset();e.scene.sensor_pos[:]=e.scene.airship_pos
    e.scene.sensor_last_visit_sec[:]=7140;e.scene.uav_battery[:]=.15
    _,reward,term,_,info=e.step(np.zeros(6,int))
    assert term and len(info['low_frame'].steps)<10
    assert info['reward_terms']['overdue_renewal']==3
    assert np.isclose(reward,sum(info['reward_terms'].values()))
    checks.append('early terminal partial frame retains exactly the actual executed renewal bonus')

    stats=reward_statistics([dict(upper_terms={'serving':1.,'overdue_renewal':1.,'dead':-2.},upper_overdue={})])
    assert stats['overdue_renewal']['absolute_share']==.25
    checks.append('absolute contribution denominator remains valid even when net reward is zero')

    # Verify the positive (not only all-zero) bonus survives the training log path.
    import torch
    from learner import Trainer
    torch.set_num_threads(1)
    cfg=yaml.safe_load((ROOT/'configs/joint.yaml').read_text())
    t=Trainer(w,cfg,lower,'cpu')
    t.env.scene.sensor_pos[:]=t.env.scene.airship_pos
    t.env.scene.sensor_last_visit_sec[:]=4740
    def stationary(obs):
        t.last_sources=['test_stationary']*len(obs['ids'])
        return np.zeros((len(obs['ids']),2),np.float32)
    t.env.low_runner.low_policy=stationary
    with tempfile.TemporaryDirectory() as tmp:
        row=t.frame(Path(tmp))
        saved=json.loads((Path(tmp)/'frames.jsonl').read_text())
        assert row['upper_terms']['overdue_renewal']==3
        assert saved['upper_terms']['overdue_renewal']==3
        assert saved['upper_overdue']['events'][0]['age_before_service_sec']==4800
        assert np.isclose(row['upper_reward'],sum(row['upper_terms'].values()))
    checks.append('nonzero bonus and exact pre-clear event ages survive the real Trainer frames.jsonl path')
    (ROOT/'tests/OVERDUE_REPORT.json').write_text(json.dumps(dict(passed=True,checks=checks),indent=2))
    print(json.dumps(dict(passed=True,checks=checks),indent=2))

if __name__=='__main__':main()
