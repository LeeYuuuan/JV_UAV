"""Tests for actual integration, not only isolated helper correctness."""
from pathlib import Path
import sys,copy,tempfile,json
import numpy as np,torch,yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from combined import JointEnvironment,LowerView
from learner import Trainer
from lower_reference import Environment as Reference
from jv_uav.rl.mappo import gae

def config():
 p=ROOT/'configs';return [yaml.safe_load((p/n).read_text()) for n in ['environment.yaml','joint.yaml','lower.yaml']]

def run():
 torch.set_num_threads(1);w,c,l=config();e=JointEnvironment(w,l);e.reset()
 # Both lower representations encode the same physical state identically.
 refcfg=copy.deepcopy(l);refcfg.update(service_count_min=2,service_count_max=6,dispatch_every=10);ref=Reference(w,refcfg,43);v=e.low_runner.low_env.view;ref.xy=e.scene.uav_pos.copy();ref.soc=e.scene.uav_battery.copy();ref.age=e.scene.sensor_last_visit_sec.copy();ref.backlog=e.scene.sensor_backlog.copy();ref.status=np.zeros(6,np.int8);ref.step_count=0
 for k,a in ref.observation().items():assert np.array_equal(a,v.observation()[k]),k
 # Real20step service, no random dispatch and no home/full reset.
 e.low_runner.low_policy=lambda obs:np.zeros((len(obs['ids']),2),np.float32)
 for _ in range(2):e.step(np.zeros(6,np.int8))
 assert e.scene.low_step_total==20 and np.allclose(e.scene.uav_battery,1-20*326*60/450000,atol=1e-6)
 assert len(e.scene.serving_ids())==6
 # Request is not allocation, capacity4, reject2; existing charger retains dock.
 e.reset();plan=e.scheduler.make_plan(e.scene,np.ones(6,np.int8));assert sum(plan.assigned_status==2)==2 and sum(plan.assigned_status==1)==2 and sum(plan.assigned_status==0)==2
 e.scene.uav_status[:]=plan.assigned_status;e.scene.uav_battery[:]=.6
 again=e.scheduler.make_plan(e.scene,np.ones(6,np.int8));assert np.array_equal(np.flatnonzero(again.assigned_status==2),np.flatnonzero(plan.assigned_status==2))
 leave=e.scheduler.make_plan(e.scene,np.zeros(6,np.int8));assert np.all(leave.assigned_status==0)
 #FIFO chooses earliest arrival, not lowestSOC.
 e.reset();e.scene.uav_status[:]=0;e.scene.uav_status[0:2]=2;e.scene.uav_status[2:4]=1;e.scene.uav_battery[2:4]=[.8,.1];e.scheduler.arrival={0:0,1:0,2:1,3:2};action=np.array([0,1,1,1,0,0],np.int8);plan=e.scheduler.make_plan(e.scene,action);assert plan.assigned_status[2]==2 and plan.assigned_status[3]==1
 # Context return/SOC is consistent with frame-end actual energy settlement.
 e.reset();e.scene.uav_pos[0]=[3000,2000];e.scene.uav_battery[0]=.5;contexts=[]
 def observe_charge(obs):
  contexts.append(copy.deepcopy(obs));return np.zeros((len(obs['ids']),2),np.float32)
 e.low_runner.low_policy=observe_charge
 _,_,_,_,info=e.step(np.array([1,0,0,0,0,0],np.int8))
 assert contexts[0]['status'][0]==1 and 0 not in contexts[0]['ids']
 assert np.allclose(contexts[9]['xy'][0],e.scene.airship_pos)
 expected=.5-float(info['frame_plan'].return_energy_frac[0])+float(info['settlement']['charge_added_frac'][0])
 assert np.isclose(e.scene.uav_battery[0],expected,atol=1e-6)
 assert contexts[9]['soc'][0]<e.scene.uav_battery[0]
 # Large diagonal action physically limited to180m.
 e.reset();e.low_runner.low_env.view.plan=None;r=e.low_runner.low_env.step(np.ones((6,2),np.float32));assert np.allclose(r.move_distance_m,180,atol=.001)
 # Physical scenarios exercise reference responsibility and exact nonoverlap.
 for soc,expected in [(.395,1.),(.420,.5),(.500,0.)]:
  e.reset();e.scene.uav_battery[0]=soc;plan=e.scheduler.make_plan(e.scene,np.zeros(6,np.int8));e.failure_assessor.begin_frame(plan,e.scene);record=e.failure_assessor.assess(0,'final_return_infeasible',e.scene);assert record['upper_weight']==expected and record['upper_weight']+record['lower_weight']==1
 # Actual frame-end failure classification drives exactly weighted upper/lower costs.
 for soc,upper_w in [(.395,1.),(.420,.5),(.500,0.)]:
  e.reset();e.scene.uav_battery[0]=soc
  def outward(obs):
   a=np.zeros((len(obs['ids']),2),np.float32)
   if 0 in obs['ids']:a[list(obs['ids']).index(0),0]=1
   return a
  e.low_runner.low_policy=outward
  _,_,term,_,info=e.step(np.zeros(6,np.int8));records=info['failure_records'];assert term and len(records)==1 and records[0]['upper_weight']==upper_w
  last=info['low_frame'].steps[-1];assert np.isclose(last.reward_terms['return_failure'],-(1-upper_w)*(15+1.875),atol=1e-5)
  assert np.isclose(info['reward_terms']['dead'],-upper_w)
 # PPO GAE supports resets inside an unfilled rollout; no propagation across dead episodes.
 adv,target=gae(np.array([1.,2.,3.]),np.zeros(3),[False,True,False],4.,.95,.95)
 assert abs(adv[1]-2)<1e-6 and abs(adv[0]-(1+.95*.95*2))<1e-6 and abs(target[2]-6.8)<1e-6
 #Actual learner updates, episode boundary, staged switch and resume including pending transition.
 w,c,l=config();c.update(episode_frames=2,upper_rollout_steps=4,stage_switch_sac_updates=8);w['time']['episode_upper_frames']=2;l['sac'].update(batch_size=4,learning_starts=4,replay_capacity=128)
 t=Trainer(w,c,l,'cpu')
 for _ in range(4):t.frame()
 assert t.upper_updates==1 and len(t.rollout)==0 and t.sac_updates==9 and len(t.replay.items)>8 and t.episodes>=2
 before=t.sac_updates
 for _ in range(4):t.frame()
 assert t.upper_updates==2 and t.sac_updates==before+1
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp)/'checkpoint.pt';t.save(p);expected=t.frame();a={k:v.clone() for k,v in t.sac.actor.state_dict().items()};restored=Trainer.load(p,'cpu');actual=restored.frame()
  assert expected['requests']==actual['requests'] and expected['upper_reward']==actual['upper_reward'] and restored.low_steps==t.low_steps
  for k,v in a.items():assert torch.equal(v,restored.sac.actor.state_dict()[k])
 # Evaluation changes neither training RNG nor physics; return remains finite.
 phy=t.env.scene.uav_pos.copy();rng=torch.get_rng_state().clone();summary,payload=t.evaluate(1001);assert np.isfinite(summary['lower_return']) and np.array_equal(phy,t.env.scene.uav_pos) and torch.equal(rng,torch.get_rng_state())
 report=dict(passed=True,checks=['lower-observation parity','20step noreset','slot capacities/retention/leave','arrivalFIFO','180m clipping','upper/shared/lower reference responsibility','GAE masks/bootstrap','actual SAC+PPO+episode resets','dense-to-matched stage','pending transition exact resume','isolated deterministic evaluation'])
 (ROOT/'tests/REPORT.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':run()
