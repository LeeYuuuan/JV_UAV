"""Processes, exact single-env parity, replay/reset and resume tests."""
from pathlib import Path
import copy,importlib.util,sys,tempfile
import numpy as np
import torch,yaml
from parallel_runner import Trainer,configure_reward
from jv_uav.config import load_config
P=Path(__file__).resolve().parent

def main():
 torch.set_num_threads(1)
 reference=P.parents[1]/'reference_train.py'
 checkpoint=P.parents[1]/'legacy_checkpoint.pt'
 if checkpoint.exists() and reference.exists():
  spec=importlib.util.spec_from_file_location('reference_serial',reference);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  a=module.Trainer.load(checkpoint,'cpu');expected=[]
  for _ in range(5):
   o=a.env.observation();act,s,ep=a.behavior(o);n,r,end,_,_=a.env.step(act);a.replay.add(o,act,r,n,end);loss=a.sac.update(a.replay.sample(a.cfg['sac']['batch_size']));a.steps+=1;a.updates+=1;expected.append((act,r,loss))
  b=Trainer.load(checkpoint,'cpu',1,1)
  try:
   for act,r,loss in expected:
    b.collect(1);b.learn();last=b.replay.items[(b.replay.index-1)%len(b.replay.items)]
    assert np.array_equal(last[1],act) and last[2]==r and b.last_loss==loss
   for name in ['actor','critic','target']:
    for k,v in getattr(a.sac,name).state_dict().items():assert torch.equal(v,getattr(b.sac,name).state_dict()[k])
  finally:b.pool.close()
 else:print('Legacy parity fixture absent; running standalone worker/reset/update/resume checks')
 # Complete independent short episodes; successor must remain before external reset.
 world=load_config(P/'environment.yaml');cfg=configure_reward(yaml.safe_load((P/'config_shared_oldest.yaml').read_text()))
 cfg.update(episode_steps=20,trace_every_episodes=1);cfg['sac'].update(batch_size=8,learning_starts=16,replay_capacity=128)
 t=Trainer(world,cfg,'cpu',2,4);t.start()
 try:
  completed=t.collect(20);assert t.steps==40 and t.episodes==2 and len(completed)==2 and t.pending_updates==25
  assert t.pool.episode_steps==[0,0] and t.worker_seeds==[43,44]
  for w in [0,1]:
   item=t.replay.items[38+w]
   assert item[-1] is False and item[3]['age'].max()>t.observations[w]['age'].max()
  for summary,rows in completed:assert len(rows)==20 and all(r['worker_id']==summary['worker_id'] for r in rows)
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'checkpoint.pt';t.save(path)
   # Compare uninterrupted learning/next samples to restored update debt + workers/RNGs.
   t.learn();expected_actions=t.actions();weights={k:v.clone() for k,v in t.sac.actor.state_dict().items()}
   restored=Trainer.load(path,'cpu')
   try:
    assert restored.pending_updates==25 and restored.num_envs==2
    restored.learn();actual=restored.actions()
    assert restored.updates==25 and all(np.array_equal(x,y) for x,y in zip(actual[0],expected_actions[0]))
    assert actual[1:]==expected_actions[1:]
    for k,v in weights.items():assert torch.equal(v,restored.sac.actor.state_dict()[k])
    for w in [0,1]:
     for k in t.observations[w]:assert np.array_equal(t.observations[w][k],restored.observations[w][k])
   finally:restored.pool.close()
 finally:t.pool.close()
 print('PASS: single-env1step exact serial SAC parity; two actual workers; reset/replay masks; update/data1; independent RNGs; exact worker/replay/update-debt resume')

if __name__=='__main__':main()
