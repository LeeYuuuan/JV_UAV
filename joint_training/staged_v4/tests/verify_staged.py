from pathlib import Path
import sys,copy,json,tempfile,hashlib
import numpy as np
import torch,yaml
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code/vendor')]
from combined import JointEnvironment
from learner import Trainer

def digest(module):
    h=hashlib.sha256()
    for v in module.state_dict().values():h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def main():
    torch.set_num_threads(1)
    world=yaml.safe_load((ROOT/'configs/environment.yaml').read_text());lower=yaml.safe_load((ROOT/'configs/lower.yaml').read_text());cfg=yaml.safe_load((ROOT/'configs/joint.yaml').read_text())
    checks=[]
    for n in [1,2]:
        e=JointEnvironment(world,lower);e.reset();e.scene.uav_status[:n]=2;e.scene.uav_battery[:n]=.1
        seen=[]
        def policy(obs):seen.append((e.scene.step_in_frame,obs['soc'][0]));return np.zeros((len(obs['ids']),2),np.float32)
        e.low_runner.low_policy=policy;a=np.zeros(6,int);a[:n]=1;e.step(a)
        gain=.8 if n==1 else 2/3
        assert np.isclose(e.scene.uav_battery[0],.1+gain)
        assert np.isclose(dict(seen)[5],.1+gain/2)
    checks.append('single600/two500 and matching in-frame SOC projection')
    e=JointEnvironment(world,lower);e.reset();e.scene.uav_status[:3]=[2,2,1];e.scene.uav_battery[:3]=[.8,.8,.3];e.scheduler.wait_queue=[2]
    e.step(np.array([1,1,1,0,0,0]));assert e.scene.uav_status[:3].tolist()==[2,2,1];assert e.scene.full_pending[:3].tolist()==[True,True,False]
    plan=e.scheduler.make_plan(e.scene,np.array([1,1,1,0,0,0]));assert plan.assigned_status[:3].tolist()==[2,1,2]
    assert e.scheduler.last_released.tolist()==[0,1] and e.scheduler.last_promoted.tolist()==[2]
    checks.append('full_pending observed before release; prior waiters promoted before new requests')
    e=JointEnvironment(world,lower);e.reset();e.scene.uav_status[:3]=[2,2,1];e.scene.uav_battery[:3]=[1,.2,.3];e.scene.full_pending[0]=True;e.scheduler.wait_queue=[2]
    plan=e.scheduler.make_plan(e.scene,np.array([0,1,0,1,0,0]));assert plan.assigned_status[2]==0 and plan.assigned_status[3]==2 and plan.assigned_status[1]==2
    checks.append('waiting can leave before promotion; continuing partial charger retained')
    e=JointEnvironment(world,lower);e.reset()
    for _ in range(2):e.step(np.zeros(6,int))
    assert np.all(e.scene.uav_battery<.2) and np.all(e.scene.uav_status==0)
    checks.append('20physicalsteps no artificial reset/refill')
    sys.path.insert(0,str(ROOT/'tests'))
    from reference_charging import ChargingEnvMultiFIFO,EnergyModel,EnergyModelConfig
    rng=np.random.default_rng(123)
    compatible=copy.deepcopy(world);compatible['energy']['service_to_airship_height_m']=0
    for _ in range(100):
        old=ChargingEnvMultiFIFO(6,None,EnergyModel(EnergyModelConfig(return_table_path='')),fixed_serving_energy=326*600/450000,fixed_backlog_by_serving={i:170 for i in range(2,7)})
        old.reset();new=JointEnvironment(compatible,lower);new.reset()
        order=rng.permutation(6);nc=int(rng.integers(3));nw=int(rng.integers(3));status=np.zeros(6,int);status[order[:nc]]=2;status[order[nc:nc+nw]]=1
        battery=rng.uniform(.45,1,6);pending=(status==2)&(rng.random(6)<.5);battery[pending]=1
        queue=rng.permutation(np.flatnonzero(status==1)).tolist();old.wait_queue=queue.copy();new.scheduler.wait_queue=queue.copy()
        for u in range(6):old.uavs[u].status=int(status[u]);old.uavs[u].battery=float(battery[u]);old.uavs[u].full_pending=bool(pending[u])
        new.scene.uav_status[:]=status;new.scene.uav_battery[:]=battery;new.scene.full_pending[:]=pending
        actions=rng.integers(2,size=6);_,_,_,oldinfo=old.step(1-actions);_,_,_,_,info=new.step(actions)
        assert oldinfo['allocated_status']==info['frame_plan'].assigned_status.tolist()
        assert [u.status for u in old.uavs]==new.scene.uav_status.tolist()
        assert np.allclose([u.battery for u in old.uavs],new.scene.uav_battery,atol=1e-6)
        assert [u.full_pending for u in old.uavs]==new.scene.full_pending.tolist()
        assert old.wait_queue==new.scheduler.wait_queue
    checks.append('100 randomized zero-return cases match historical allocation, next status, battery, full_pending and FIFO queue')

    cfg=copy.deepcopy(cfg);cfg['episode_frames']=2;cfg['upper_rollout_steps']=8;cfg['upper']['epochs']=1;cfg['upper']['minibatch_frames']=4
    cfg['schedule']=dict(upper_updates=2,lower_steps=100,critic_warmup_updates=20)
    world=copy.deepcopy(world);world['time']['episode_upper_frames']=2
    lower=copy.deepcopy(lower);lower['sac'].update(hidden=32,batch_size=4,learning_starts=8,replay_capacity=100)
    t=Trainer(world,cfg,lower,'cpu');frozen=digest(t.sac.actor);critic=digest(t.sac.critic);alpha=t.sac.log_alpha.detach().clone();upper_before=digest(t.upper.actor)
    while t.stage() in ('upper','upper_finish_episode'):
        t.frame();assert digest(t.sac.actor)==frozen and digest(t.sac.critic)==critic and torch.equal(t.sac.log_alpha.detach(),alpha)
        assert t.sac_updates==0
    assert t.upper_updates==2 and digest(t.upper.actor)!=upper_before
    assert len(t.rollout)==0 and len(t.replay.items)==0
    checks.append('upper-only PPO updates; lower actor/critics/alpha frozen; clean replay on phase boundary')
    upper_fixed=digest(t.upper.actor);upper_critic_fixed=digest(t.upper.critic)
    original=t.sac.update;warm_checks=[]
    def update(batch,*,update_actor=True):
        before=digest(t.sac.actor);a=t.sac.log_alpha.detach().clone();result=original(batch,update_actor=update_actor)
        if not update_actor:assert digest(t.sac.actor)==before and torch.equal(t.sac.log_alpha.detach(),a);warm_checks.append(True)
        return result
    t.sac.update=update
    while t.stage()=='critic_warmup':t.frame()
    assert len(warm_checks)==20 and t.critic_warmup_updates==20 and digest(t.sac.critic)!=critic
    checks.append('critic-only warmup leaves actor and alpha unchanged')
    t.sac.update=original
    while t.stage()=='lower' and (t.episode_over or t.pending is None or t.lower_actor_updates==0):t.frame()
    assert t.lower_actor_updates>0 and digest(t.sac.actor)!=frozen
    assert digest(t.upper.actor)==upper_fixed and digest(t.upper.critic)==upper_critic_fixed and t.upper_updates==2
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'state.pt';t.save(path);r1=t.frame();a1=digest(t.sac.actor)
        restored=Trainer.load(path,'cpu');r2=restored.frame()
        assert r1['requests']==r2['requests'] and r1['upper_reward']==r2['upper_reward'] and a1==digest(restored.sac.actor)
        assert restored.stage()==t.stage() and restored.env.scene.full_pending.tolist()==t.env.scene.full_pending.tolist()
        assert restored.env.scheduler.wait_queue==t.env.scheduler.wait_queue
    checks.append('lower-only SAC updates; upper actor/critic fixed; exact resumed next frame including queue/pending/full_pending')
    while t.stage()!='complete':t.frame()
    assert t.lower_phase_steps>=100 and t.lower_phase_steps<=109
    checks.append('configured lower budget completes at a physical frame boundary')
    report=dict(passed=True,checks=checks)
    (ROOT/'tests/REPORT.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
