"""Shared target input, nearest-serving potential and reward regression."""
from pathlib import Path
import copy,tempfile
import numpy as np
import torch,yaml
from train import Trainer,configure_reward,validate
from environment import Environment,Status
from jv_uav.config import load_config
P=Path(__file__).resolve().parent
def main():
 torch.set_num_threads(1)
 cfg=yaml.safe_load((P/'config.yaml').read_text());world=load_config(P/'environment.yaml')
 c=configure_reward(cfg,target_mode='shared_oldest');validate(c,world)
 assert c['target_count']==1 and cfg['target_count']==6
 try:configure_reward(c,resume=True,target_mode='unique_per_uav')
 except ValueError:pass
 else:raise AssertionError('target mode changed on resume')
 e=Environment(world,c,43);e.status[:]=Status.IDLE;e.status[:2]=Status.SERVING
 e.age[:]=0;e.age[0]=1000;e.sensor_xy[0]=e.home+[1000,0];e.xy[1]=e.home+[800,0]
 o=e.observation();assert o['targets'].shape==(1,2) and o['target_mask'].tolist()==[True]
 assert o['assigned_ids'].tolist()==[0,0,-1,-1,-1,-1] and e.reward_targets()[0].tolist()==[0]
 assert np.isclose(e.potential(),np.exp(-(200-e.radius)/1800))
 before=e.potential();e.xy[0]=e.home+[-1000,0];assert e.potential()==before
 e.xy[1]=e.home+[900,0];assert e.potential()==1
 # Charging UAV near target never determines the service potential.
 e.status[1]=Status.CHARGING;assert e.shared_goal_diagnostics(e.observation())['nearest_uav']==0 and e.potential()<before
 # Age priority, nearest-to-fleet tie break, stable repeated calls.
 e.age[:]=1000;e.sensor_xy[:]=e.home+[1500,1500];e.sensor_xy[7]=e.xy[0]+[200,0];e.sensor_xy[8]=e.sensor_xy[7]
 assert e.observation()['target_ids'].tolist()==[7]
 e.age[9]=1001;assert e.observation()['target_ids'].tolist()==[9]
 a=e.observation();b=e.observation()
 for k in a:assert np.array_equal(a[k],b[k])
 e.status[:]=Status.CHARGING;assert e.potential()==0 and not e.observation()['target_mask'].any()
 for variant in ['max_collect_discounted','collect_difference']:
  for mode in ['real','none']:
   cc=configure_reward(c,variant=variant,energy_mode=mode);e=Environment(world,cc,43);rng=np.random.default_rng(101)
   for t in range(300):
    o=e.observation();assert o['target_mask'].sum()<=1
    if len(o['ids']):assert len(set(o['assigned_ids'][o['ids']]))==1
    _,r,term,trunc,row=e.step(rng.uniform(-1,1,(len(o['ids']),2)))
    assert row['input_target_ids']==o['target_ids'][o['target_mask']].tolist()
    assert len(row['input_target_ids'])<=1
    assert np.isclose(row['terms']['collection'],row['pnorm']/2000)
    assert np.isclose(row['terms']['shaping'],.5*(row['shaping_gamma']*row['potential_after']-row['potential_before']))
    assert np.isclose(r,sum(row['terms'].values())) and not term
    if row['shared_goal_after']['nearest_distance_m'] is not None:
     assert np.isclose(row['potential_after'],np.exp(-max(row['shared_goal_after']['nearest_distance_m']-e.radius,0)/1800))
   assert trunc and abs(e.summary()['discounted_shaping_identity_error'])<1e-9
   t=Trainer(world,cc,'cpu')
   for _ in range(24):
    o=t.env.observation();act,_,_=t.behavior(o);n,r,end,_,_=t.env.step(act);t.replay.add(o,act,r,n,end);t.steps+=1
   t.last_loss=t.sac.update(t.replay.sample(16));t.updates=1
   assert all(np.isfinite(v) for v in t.last_loss.values())
   with tempfile.TemporaryDirectory() as folder:
    f=Path(folder)/'checkpoint.pt';t.save(f)
    a,ss,_=t.behavior(t.env.observation());expected=t.env.step(a)
    restored=Trainer.load(f,'cpu');b,tt,_=restored.behavior(restored.env.observation());actual=restored.env.step(b)
    assert ss==tt and np.array_equal(a,b) and expected[1]==actual[1]
    for k in actual[0]:assert np.array_equal(actual[0][k],expected[0][k])
 print('PASS: one global oldest target, ties/empty masks, nearest SERVING distance, both rewards and energy modes, 300-step identities, SAC and exact resume')
if __name__=='__main__':main()
