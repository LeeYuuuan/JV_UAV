"""One lower learner and one upper learner, with explicit frame-boundary replay."""
from pathlib import Path
import sys,copy,random,json,gzip,hashlib,time
import numpy as np
import torch
from combined import JointEnvironment
from lower_agent import SAC,Replay
from jv_uav.rl.mappo import MAPPO
from jv_uav.rl.observations import upper_observation
from upper_overdue import reward_statistics

def json_value(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)
def append(path,value):
    with Path(path).open('a',encoding='utf-8') as f:f.write(json.dumps(value,default=json_value,separators=(',',':'),allow_nan=False)+'\n');f.flush()

def write(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,default=json_value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

class Trainer:
    def __init__(self,world,cfg,lower,device):
        if not world['reward'].get('upper_collection_features') or not cfg['upper'].get('include_collection_features'):
            raise ValueError('v5 requires matching local-age features in environment and upper model')
        self.world=copy.deepcopy(world);self.cfg=copy.deepcopy(cfg);self.lower=copy.deepcopy(lower);self.device=device
        random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);self.rng=np.random.default_rng(cfg['seed']+200)
        self.env=JointEnvironment(world,lower);self.env.reset();self.sac=SAC(self.env.low_runner.low_env.view,lower['sac'],device);self.upper=MAPPO(6,cfg['upper'],device);self.replay=Replay(lower['sac']['replay_capacity'],cfg['seed']+1)
        self.frames=self.low_steps=self.sac_updates=self.upper_updates=self.episodes=0;self.rollout=[];self.pending=None;self.episode_over=False;self.history=[];self.evals=[];self.losses=[];self.last_loss={};self.episode_upper_return=0.;self.episode_lower_return=0.;self.output=None;self.timing={};self.pretrained={};self.attach()
        self.phase_name='upper';self.lower_phase_steps=0;self.lower_train_steps=0;self.critic_warmup_updates=0;self.lower_actor_updates=0;self.phase_checkpoint_due=[]
        self.apply_trainability()
        self.episode_upper_frames=[]
        self.last_upper_reward_statistics={}
    def timed(self,name,fn,*args,**kwargs):
        start=time.perf_counter()
        try:return fn(*args,**kwargs)
        finally:self.timing[name]=self.timing.get(name,0.)+time.perf_counter()-start
    def attach(self):self.env.low_runner.low_policy=self.low_policy;self.env.low_runner.on_step=self.record_low
    def stage(self):return self.phase_name
    def apply_trainability(self):
        self.upper.actor.requires_grad_(self.stage()=='upper');self.upper.critic.requires_grad_(self.stage()=='upper')
        self.sac.actor.requires_grad_(self.stage()=='lower');self.sac.critic.requires_grad_(self.stage() in ('critic_warmup','lower'))
        self.sac.target.requires_grad_(False);self.sac.log_alpha.requires_grad_(self.stage()=='lower')
    def change_phase(self,phase):
        previous=self.phase_name;self.phase_name=phase;self.apply_trainability()
        if phase=='critic_warmup' or (phase=='lower' and previous=='upper_finish_episode'):
            self.replay=Replay(self.lower['sac']['replay_capacity'],self.cfg['seed']+201)
        self.phase_checkpoint_due.append(phase)
        if self.output:append(self.output/'stage_events.jsonl',dict(previous=previous,phase=phase,frames=self.frames,low_steps=self.low_steps,upper_updates=self.upper_updates,sac_updates=self.sac_updates,lower_phase_steps=self.lower_phase_steps))
    def lower_update(self):
        if self.stage() not in ('critic_warmup','lower'):return
        if self.lower_phase_steps<self.lower['sac']['learning_starts'] or len(self.replay.items)<self.lower['sac']['batch_size']:return
        actor=self.stage()=='lower'
        self.last_loss.update(self.timed('sac_update',self.sac.update,self.replay.sample(self.lower['sac']['batch_size']),update_actor=actor));self.sac_updates+=1
        if actor:self.lower_actor_updates+=int(self.last_loss['actor_updated'])
        else:self.critic_warmup_updates+=1
        if self.sac_updates%100==0:
            row=dict(frames=self.frames,low_steps=self.low_steps,sac_updates=self.sac_updates,phase=self.stage(),**self.last_loss);self.losses.append(row)
            if self.output:append(self.output/'lower_losses.jsonl',row)
        if not actor and self.critic_warmup_updates>=self.cfg['schedule']['critic_warmup_updates']:self.change_phase('lower')
    def finish(self,next_obs,terminal=False,tail=0.):
        if self.pending is None:return
        obs,action,result,row=self.pending;self.pending=None;beta=self.lower['reward']['potential_beta'];gamma=self.lower['sac']['gamma'];view=self.env.low_runner.low_env.view
        phi0=view.potential(obs);phi1=0. if terminal else view.potential(next_obs);result.reward_terms['shaping']=beta*(gamma*phi1-phi0)
        if tail:result.reward_terms['terminal_tail']=tail
        result.reward=float(sum(result.reward_terms.values()));row.update(reward=result.reward,terms=copy.deepcopy(result.reward_terms),terminal=terminal)
        self.env.rows.append(row);self.episode_lower_return+=result.reward
        if self.stage() in ('critic_warmup','lower'):
            self.replay.add(obs,action,result.reward,next_obs,terminal);self.lower_update()
        if self.output:
            if row['step']%10==0 or terminal:append(self.output/'lower_steps.jsonl',dict(step=row['step'],training_low_steps=self.low_steps,episode=self.episodes+1,phase=row['phase_at_action'],action_sources=row['action_sources'],charging_power_w=row['charging_power_w'],reward=row['reward'],terms=row['terms'],max_backlog=row['max_backlog'],active_uav_ids=row['action_ids'],upper_overdue=row['upper_overdue']))
            for event in row['events']:append(self.output/'safety_events.jsonl',dict(event,training_episode=self.episodes+1,training_frames=self.frames+1,training_low_steps=self.low_steps))
    def low_policy(self,obs):
        self.finish(obs)
        if self.stage()!='lower':
            self.last_sources=['frozen_mean']*len(obs['ids']);return self.timed('lower_action',self.sac.act,obs,deterministic=True)
        a=self.timed('lower_action',self.sac.act,obs);ex=self.lower['exploration'];eps=ex['epsilon_start']+(ex['epsilon_end']-ex['epsilon_start'])*min(1.,self.lower_train_steps/ex['decay_steps']);sources=[]
        for k,u in enumerate(obs['ids']):
            kind='actor'
            if self.rng.random()<eps:
                v=self.rng.random()
                if v<ex['random_probability']:a[k]=self.rng.uniform(-1,1,2);kind='random'
                elif v<ex['random_probability']+ex['greedy_probability'] and obs['assigned_valid'][u]:
                    delta=obs['assigned_xy'][u]-obs['xy'][u];a[k]=delta/max(self.env.scene.max_move_distance_m,float(np.linalg.norm(delta)));kind='greedy'
            sources.append(kind)
        self.last_sources=sources;return a
    def make_row(self,action,r):
        scene=self.env.scene;obs=r.joint_obs;view=self.env.low_runner.low_env.view;now=view.observation();covered=np.flatnonzero(r.sensor_owner>=0)
        events=[]
        for u in r.dead_during_step:events.append(dict(type='actual_depletion',uav=int(u),episode_step=scene.low_step_total,position=r.position_after[u].tolist()))
        for record in r.failure_records:
            if record['failure_type']=='return_failed_during_settlement':events.append(dict(type='actual_return_depletion',uav=int(record['uav_id']),episode_step=scene.low_step_total,position=scene.uav_pos[record['uav_id']].tolist()))
        for u in r.return_unsafe_ids:events.append(dict(type='unable_to_return',uav=int(u),episode_step=scene.low_step_total,position=r.position_after[u].tolist(),soc=float(scene.uav_battery[u]),required=float(r.joint_required[u])))
        return dict(step=scene.low_step_total,phase_at_action=self.stage(),action_sources=self.last_sources.copy(),charging_power_w=self.env.energy_model.charging_power_w,action_ids=r.serving_ids.tolist(),action=action.tolist(),position_before=obs['xy'].tolist(),position_after=now['xy'].tolist(),returning_ids=np.flatnonzero(obs['status']==1).tolist(),soc_before=obs['soc'].tolist(),soc_after=now['soc'].tolist(),backlog=r.packets_post_service.tolist(),max_backlog=r.system_max_post_service,mean_backlog=r.system_mean_post_service,covered_ids=covered.tolist(),collected=float(r.collected_per_sensor.sum()),terms=copy.deepcopy(r.reward_terms),reward=r.reward,events=events,failure_records=r.failure_records,upper_overdue=copy.deepcopy(r.upper_overdue))
    def record_low(self,obs,action,result):
        if self.pending is not None:raise RuntimeError('Pending transition must finish before next lower action')
        if self.stage() in ('critic_warmup','lower'):self.lower_phase_steps+=1
        if self.stage()=='lower':self.lower_train_steps+=1
        self.low_steps+=1;self.pending=(copy.deepcopy(result.joint_obs),action.copy(),result,self.make_row(action,result))
        if result.step_in_frame<self.env.scene.low_steps_per_frame-1 and not result.dead_during_step.size:self.finish(self.env.low_runner.low_env.observation())
    def frame(self,output=None):
        self.output=output
        if self.episode_over:self.env.reset(reset_rng=False);self.episode_upper_return=0.;self.episode_lower_return=0.;self.episode_over=False;self.episode_upper_frames=[]
        obs=upper_observation(self.env.scene,self.env.energy_model,'current_soc_return_soc');action,logp,value,probs=self.upper.act(obs,deterministic=self.stage()!='upper',include_probabilities=True);phase=self.stage()
        _,reward,term,trunc,info=self.env.step(action);self.frames+=1;self.episode_upper_return+=reward;done=term or trunc
        if done:
            nextobs=self.env.low_runner.low_env.observation();tail=0.
            if term and self.cfg['terminal_failure_tail']:
                weights=[r['lower_weight'] for r in info['failure_records']];weight=float(np.mean(weights)) if weights else 0.;remaining=max(0,self.cfg['episode_frames']*10-self.env.scene.low_step_total);k=np.arange(1,remaining+1);b=self.env.scene.sensor_backlog.max();arrival=self.world['sensors']['arrival_rate_per_sec']*60
                tail=-weight*float(np.sum(self.lower['sac']['gamma']**k*(b+k*arrival)/self.lower['reward']['backlog_reference_packets']))
            self.finish(nextobs,term,tail);self.episodes+=1;self.episode_over=True
        if phase=='upper':self.rollout.append(dict(obs=obs,action=action,logp=logp,value=value,reward=reward,done=done,upper_terms=copy.deepcopy(info['reward_terms']),upper_overdue=copy.deepcopy(info['upper_overdue'])))
        if len(self.rollout)==self.cfg['upper_rollout_steps']:
            self.last_upper_reward_statistics=reward_statistics(self.rollout)
            if output:append(output/'upper_update_rewards.jsonl',dict(frames=self.frames,upper_update=self.upper_updates+1,rollout_frames=len(self.rollout),statistics=self.last_upper_reward_statistics))
            bootstrap=0. if done else self.upper.value(upper_observation(self.env.scene,self.env.energy_model,'current_soc_return_soc'))
            self.last_loss.update(self.timed('upper_update',self.upper.update,self.rollout,bootstrap,upper_steps=self.frames));self.rollout=[];self.upper_updates+=1
            self.losses.append(dict(frames=self.frames,low_steps=self.low_steps,upper_updates=self.upper_updates,sac_updates=self.sac_updates,**self.last_loss))
            if output:append(output/'losses.jsonl',self.losses[-1])
            if self.upper_updates>=self.cfg['schedule']['upper_updates']:self.change_phase('upper_finish_episode')
        plan=info['frame_plan'];row=dict(frames=self.frames,training_episode=self.episodes if done else self.episodes+1,frame_in_episode=len(self.env.trace.frames),low_steps=self.low_steps,upper_reward=reward,upper_terms=info['reward_terms'],requests=action.tolist(),request_probabilities=probs.tolist(),assigned_status=plan.assigned_status.tolist(),soc_start=plan.frame_start_battery.tolist(),soc_end=self.env.scene.uav_battery.tolist(),request_count=int(action.sum()),charging_count=int(np.sum(plan.assigned_status==2)),waiting_count=int(np.sum(plan.assigned_status==1)),serving_count=int(np.sum(plan.assigned_status==0)),failure_records=info['failure_records'],terminated=term,truncated=trunc,phase=self.stage())
        row.update(upper_local_age_features=obs['actor'][0,-12:].reshape(6,2).tolist(),upper_return_soc=obs['actor'][0,18:24].tolist(),upper_status_before=obs['actor'][:,12:16].argmax(axis=1).tolist())
        row.update(phase=phase,phase_after=self.stage(),charging_power_w=self.env.energy_model.charging_power_w,next_status=self.env.scene.uav_status.tolist(),full_pending=self.env.scene.full_pending.tolist(),lower_phase_steps=self.lower_phase_steps,lower_actor_updates=self.lower_actor_updates,critic_warmup_updates=self.critic_warmup_updates)
        row['upper_overdue']=info['upper_overdue']
        self.episode_upper_frames.append(dict(upper_terms=copy.deepcopy(row['upper_terms']),upper_overdue=copy.deepcopy(row['upper_overdue'])))
        if output:append(output/'frames.jsonl',row)
        if done:
            rr=self.env.rows;item=dict(episode=self.episodes,training_steps=self.low_steps,frames=self.frames,physical_steps=self.env.scene.low_step_total,upper_return=self.episode_upper_return,lower_return=self.episode_lower_return,mean_max_backlog=float(np.mean([r['max_backlog'] for r in rr])),death_count=sum(e['type'].startswith('actual_') for r in rr for e in r['events']),unsafe_check_count=sum(e['type']=='unable_to_return' for r in rr for e in r['events']),terminated=term,truncated=trunc)
            item['upper_reward_statistics']=reward_statistics(self.episode_upper_frames)
            self.history.append(item)
            if output:
                append(output/'episodes.jsonl',item)
                if self.episodes%10==0:
                    folder=output/'episode_traces';folder.mkdir(exist_ok=True)
                    with gzip.open(folder/f'episode_{self.episodes:06d}.json.gz','wt') as f:json.dump(rr,f,separators=(',',':'))
        if done and self.stage()=='upper_finish_episode':
            self.change_phase('critic_warmup' if self.cfg['schedule']['critic_warmup_updates'] else 'lower')
        if self.stage() in ('critic_warmup','lower') and self.lower_phase_steps>=self.cfg['schedule']['lower_steps']:self.change_phase('complete')
        return row
    def evaluate(self,seed):
        world=copy.deepcopy(self.world);world['seeds']['dynamics_seed']=seed;e=JointEnvironment(world,self.lower);e.reset();records=[];pending=[];upper_return=0.
        def finish(nxt,terminal=False):
            if pending:
                a,r,row=pending.pop();v=e.low_runner.low_env.view;r.reward_terms['shaping']=self.lower['reward']['potential_beta']*((0 if terminal else self.lower['sac']['gamma']*v.potential(nxt))-v.potential(r.joint_obs));row['terms']=dict(r.reward_terms);row['reward']=sum(row['terms'].values());records.append(row)
        def act(obs):finish(obs);return self.sac.act(obs,deterministic=True)
        def record(obs,a,r):
            covered=np.flatnonzero(r.sensor_owner>=0);after=e.low_runner.low_env.observation();row=dict(step=e.scene.low_step_total,position_before=r.joint_obs['xy'].tolist(),position_after=after['xy'].tolist(),returning_ids=np.flatnonzero(r.joint_obs['status']==1).tolist(),soc_before=r.joint_obs['soc'].tolist(),soc_after=after['soc'].tolist(),backlog=r.packets_post_service.tolist(),max_backlog=r.system_max_post_service,mean_backlog=r.system_mean_post_service,action_ids=r.serving_ids.tolist(),covered_ids=covered.tolist(),dead=sorted(set(r.dead_during_step.tolist()+[int(f['uav_id']) for f in r.failure_records if f['failure_type']=='return_failed_during_settlement'])),unsafe=r.return_unsafe_ids.tolist(),upper_overdue=copy.deepcopy(r.upper_overdue));pending.append((a,r,row))
            if r.step_in_frame<9 and not r.dead_during_step.size:finish(e.low_runner.low_env.observation())
        e.low_runner.low_policy=act;e.low_runner.on_step=record;frames=[]
        while True:
            ob=upper_observation(e.scene,e.energy_model,'current_soc_return_soc');a,_,_,p=self.upper.act(ob,deterministic=True,include_probabilities=True);_,r,t,tr,info=e.step(a);upper_return+=r;frames.append(dict(frame=len(frames)+1,requests=a.tolist(),probabilities=p.tolist(),roles=info['frame_plan'].assigned_status.tolist(),soc=e.scene.uav_battery.tolist(),upper_reward=r,upper_terms=info['reward_terms'],upper_actor_observation=ob['actor'].tolist(),failure_records=info['failure_records'],upper_overdue=info['upper_overdue']))
            if t or tr:
                finish(e.low_runner.low_env.observation(),t)
                if t and self.cfg['terminal_failure_tail']:
                    weights=[r['lower_weight'] for r in info['failure_records']];weight=float(np.mean(weights)) if weights else 0.;k=np.arange(1,max(0,self.cfg['episode_frames']*10-e.scene.low_step_total)+1)
                    tail=-weight*float(np.sum(self.lower['sac']['gamma']**k*(e.scene.sensor_backlog.max()+k*self.world['sensors']['arrival_rate_per_sec']*60)/self.lower['reward']['backlog_reference_packets']))
                    records[-1]['terms']['terminal_tail']=tail;records[-1]['reward']+=tail
                break
        visited=np.zeros(e.scene.num_sensors,bool);rounds=0
        for r in records:
            visited[r['covered_ids']]=True
            if visited.all():rounds+=1;visited[:]=False
        service=sum(len(r['action_ids']) for r in records)
        upper_components={k:sum(f['upper_terms'].get(k,0.) for f in frames) for k in frames[0]['upper_terms']}
        windows=[]
        for u in range(6):
            length=0
            for row in records:
                if u in row['action_ids']:length+=1
                elif length:windows.append(length);length=0
            if length:windows.append(length)
        return dict(upper_reward_components=upper_components,upper_reward_statistics=reward_statistics(frames),service_runs_ge20=sum(n>=20 for n in windows),service_run_max=max(windows,default=0),seed=seed,phase=self.stage(),frames=self.frames,training_episode=self.episodes,eval_frames=len(frames),physical_steps=len(records),serving_mean=service/max(len(records),1),serving_total=service/10,upper_return=upper_return,lower_return=sum(r['reward'] for r in records),mean_max_backlog=float(np.mean([r['max_backlog'] for r in records])),coverage=len({i for r in records for i in r['covered_ids']})/e.scene.num_sensors,full_rounds=rounds,failed_uav_count=len(e.scene.dead_ids()),dead_count=sum(len(r['dead']) for r in records),unsafe_count=sum(len(r['unsafe']) for r in records)),dict(rows=records,frames=frames,sensor_xy=e.scene.sensor_pos.tolist())
    def save(self,path):
        policy,callback=self.env.low_runner.low_policy,self.env.low_runner.on_step;self.env.low_runner.low_policy=None;self.env.low_runner.on_step=None;self.output=None
        try:
            fields=['world','cfg','lower','frames','low_steps','sac_updates','upper_updates','episodes','rollout','pending','episode_over','history','evals','losses','last_loss','episode_upper_return','episode_lower_return','timing','pretrained']
            fields+=['phase_name','lower_phase_steps','lower_train_steps','critic_warmup_updates','lower_actor_updates','phase_checkpoint_due','episode_upper_frames','last_upper_reward_statistics']
            data={k:getattr(self,k) for k in fields};data.update(format='joint_staged_v5',env=self.env,sac=self.sac.state_dict(),upper=self.upper.state_dict(),replay=self.replay,behavior_rng=self.rng.bit_generator.state,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
            path=Path(path);tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)
        finally:self.env.low_runner.low_policy=policy;self.env.low_runner.on_step=callback
    @classmethod
    def load(cls,path,device):
        d=torch.load(path,map_location='cpu',weights_only=False)
        if d['format']!='joint_staged_v5':raise ValueError('Use a v5 checkpoint; changed upper reward requires a fresh experiment')
        obj=cls(d['world'],d['cfg'],d['lower'],device)
        for key,value in d.items():
            if key not in ['format','sac','upper','behavior_rng','torch_rng','numpy_rng','python_rng','cuda_rng']:setattr(obj,key,value)
        obj.sac.load_state_dict(d['sac']);obj.upper.load_state_dict(d['upper']);obj.rng.bit_generator.state=d['behavior_rng'];torch.set_rng_state(d['torch_rng']);np.random.set_state(d['numpy_rng']);random.setstate(d['python_rng'])
        if device=='cuda' and d['cuda_rng'] is not None:torch.cuda.set_rng_state_all(d['cuda_rng'])
        obj.apply_trainability();obj.attach();return obj
