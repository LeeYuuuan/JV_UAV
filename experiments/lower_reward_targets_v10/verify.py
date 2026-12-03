"""Formula, physical parity, reset, training and resume regression checks."""
from pathlib import Path
import copy,importlib.util,json,sys,tempfile
import numpy as np
import torch,yaml
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'src'))
from jv_uav.config import load_config
from environment import Environment,Status
from train import Trainer,configure_reward,validate

VARIANTS=('max_collect_discounted','collect_difference')
def run(baseline=None):
 torch.set_num_threads(1)
 cfg=yaml.safe_load((HERE/'config.yaml').read_text());world=load_config(HERE/'environment.yaml');count=0
 for variant in VARIANTS:
  c=configure_reward(cfg,variant=variant);validate(c,world)
  assert configure_reward(c,resume=True)==c
  for override in [dict(variant=VARIANTS[1-VARIANTS.index(variant)]),dict(gamma=.99),dict(collection_weight=2.),dict(pnorm_p=4.),dict(potential_beta=1.),dict(energy_mode='none')]:
   try:configure_reward(c,resume=True,**override)
   except ValueError:pass
   else:raise AssertionError('resume silently changed experiment')
  for mode in ['real','none']:
   cc=configure_reward(c,energy_mode=mode)
   w=copy.deepcopy(world);w['sensors']['arrival_rate_per_sec']=0
   e=Environment(w,cc,43);e.step_count=1;e.status[:]=Status.IDLE;e.status[:2]=Status.SERVING
   e.sensor_xy[:]=e.home+[1000,1000];e.sensor_xy[:2]=e.home
   e.backlog[:]=300;e.backlog[:2]=[100,200]
   row=e.step(np.zeros((2,2),np.float32))[4]
   expected=(100.**8+200.**8)**(1/8)/2000
   assert row['covered_ids']==[0,1]  # Both UAVs overlap; union counted once.
   assert np.isclose(row['terms']['collection'],expected)
   assert row['covered_pre_backlog']==[100.,200.]
   assert row['backlog'][0]==row['backlog'][1]==0
   assert np.isclose(row['terms']['task'],-.15 if variant==VARIANTS[0] else 0.)
   discount=cc['sac']['gamma'] if variant==VARIANTS[0] else 1.
   assert row['shaping_gamma']==discount
   assert np.isclose(row['terms']['shaping'],cc['reward']['potential_beta']*(discount*row['potential_after']-row['potential_before']))
   assert np.isclose(row['reward'],sum(row['terms'].values()))
   e.sensor_xy[:]=e.home+[1000,1000]
   assert e.step(np.zeros((2,2),np.float32))[4]['terms']['collection']==0
   e.status[:]=Status.IDLE
   row=e.step(np.zeros((0,2),np.float32))[4]
   assert row['terms']['collection']==0 and np.isfinite(row['reward'])
   # Complete 300-step trace includes target rebindings, dispatch, home resets and cutoff.
   e=Environment(world,cc,43);rng=np.random.default_rng(997)
   for t in range(300):
    obs=e.observation();nxt,r,term,trunc,row=e.step(rng.uniform(-1,1,(len(obs['ids']),2)))
    assert not term and trunc==(t==299)
    assert np.isclose(row['potential_after'],e.potential(nxt))
    assert np.isclose(r,sum(row['terms'].values()))
    assert row['terms']['task']==(-max(row['backlog'])/2000 if variant==VARIANTS[0] else 0.)
    if row['cycle_reset']:assert np.all(nxt['soc']==1) and np.all(nxt['xy']==e.home)
    if mode=='none':assert row['terms']['energy_deficit']==row['terms']['return_failure']==0 and np.all(e.soc==1)
   s=e.summary();assert abs(s['discounted_shaping_identity_error'])<1e-9
   if variant==VARIANTS[0]:assert abs(s['shaping_telescoping_error'])<1e-9
   else:assert s['shaping_telescoping_error'] is None and abs(s['undiscounted_difference_error'])<1e-9
   e.reset();assert e.step_count==0 and np.all(e.xy==e.home)
   count+=1
  # Real SAC update and exact resumption; original network unmodified.
  t=Trainer(world,c,'cpu')
  for _ in range(24):
   obs=t.env.observation();action,_,_=t.behavior(obs);nxt,r,term,_,_=t.env.step(action)
   t.replay.add(obs,action,r,nxt,term);t.steps+=1
  t.last_loss=t.sac.update(t.replay.sample(16));t.updates+=1
  assert all(np.isfinite(v) for v in t.last_loss.values())
  with tempfile.TemporaryDirectory() as folder:
   p=Path(folder)/'checkpoint.pt';t.save(p)
   a,sources,_=t.behavior(t.env.observation());expected=t.env.step(a)
   restored=Trainer.load(p,'cpu');b,ss,_=restored.behavior(restored.env.observation());actual=restored.env.step(b)
   assert sources==ss and np.array_equal(a,b) and expected[1]==actual[1]
   for k in expected[0]:assert np.array_equal(expected[0][k],actual[0][k])
 if baseline:
  spec=importlib.util.spec_from_file_location('v5_reference_environment',Path(baseline)/'environment.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
  for mode in ['real','none']:
   for variant in VARIANTS:
    cc=configure_reward(cfg,variant=variant,energy_mode=mode);a=Environment(world,cc,43);b=ref.Environment(world,cc,43);rng=np.random.default_rng(53)
    for step in range(600):
     if step==300:a.reset();b.reset()
     action=rng.uniform(-1,1,(len(a.ids()),2));aa=a.step(action);bb=b.step(action)
     for k in aa[0]:assert np.array_equal(aa[0][k],bb[0][k]),(step,k)
     for k in ['backlog','covered_ids','pnorm','potential_before','potential_after','soc_after','position_after','status_after','penalty_ids','next_soc','next_positions']:
      assert aa[4][k]==bb[4][k],(step,k)
     for k in ['energy_deficit','return_failure','boundary']:assert aa[4]['terms'][k]==bb[4]['terms'][k]
    count+=1
 print(f'PASS: {count} variant/mode cases; exact formulas/union/pre-clear data/empty coverage/300-step identities/reset/SAC/resume; optional 600-step original-physics parity')

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path);run(p.parse_args().baseline)
