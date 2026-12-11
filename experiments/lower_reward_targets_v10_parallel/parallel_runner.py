"""Independent V10 synchronous collectors with one serial SAC learner."""
from pathlib import Path
import argparse,copy,gzip,json,random,signal,sys
import numpy as np
import torch,yaml
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'src'))
from base_train import Trainer as BaseTrainer,FORMAT,configure_reward,write_json,append,provenance
from plots import training
from timing import Profiler,VERSION as RUNTIME_VERSION
from vector_env import VectorEnv
from jv_uav.config import load_config
LEGACY_FORMAT='displacement_reward_targets_v10'

class Trainer(BaseTrainer):
    def __init__(self,world,cfg,device,num_envs=4,rollout_steps=1):
        super().__init__(world,cfg,device)
        self.num_envs=num_envs;self.rollout_steps=rollout_steps;self.pool=None;self.stop_requested=False
        self.worker_seeds=[cfg['seed']+i for i in range(num_envs)]
        self.behavior_rngs=[np.random.default_rng(cfg['seed']+200+1000*i) for i in range(num_envs)]
        self.worker_source_counts=[dict(actor=0,greedy=0,random=0) for _ in range(num_envs)]
        self.episode_ids=list(range(1,num_envs+1));self.next_episode_id=num_envs+1;self.pending_updates=0

    def start(self,states=None):
        self.pool=self.timed('worker_startup',VectorEnv,self.world,self.cfg,self.worker_seeds,states)
        self.observations=self.pool.observations

    @classmethod
    def load(cls,path,device,num_envs=None,rollout_steps=None):
        state=torch.load(path,map_location='cpu',weights_only=False);kind=state.get('format')
        if kind not in (FORMAT,LEGACY_FORMAT) or 'replay' not in state:raise ValueError('Need a full V10/beta or parallel checkpoint.pt')
        parallel=kind==FORMAT;spec=state.get('parallel',{})
        count=spec['num_envs'] if parallel and num_envs is None else (num_envs or 4)
        horizon=spec['rollout_steps'] if parallel and rollout_steps is None else (rollout_steps or 1)
        if parallel and (count!=spec['num_envs'] or horizon!=spec['rollout_steps']):raise ValueError('Keep num_envs and rollout_steps on parallel resume')
        obj=cls(state['world'],state['cfg'],device,count,horizon);obj.sac.load_state_dict(state['sac']);obj.replay=state['replay']
        for key in ['steps','updates','episodes','history','losses','evals','source_counts','last_loss','pending_losses','best_eval_score','best_eval_step']:setattr(obj,key,state[key])
        if parallel:
            obj.worker_seeds=spec['worker_seeds'];obj.episode_ids=spec['episode_ids'];obj.next_episode_id=spec['next_episode_id'];obj.pending_updates=spec['pending_updates'];obj.worker_source_counts=spec['source_counts']
            for rng,value in zip(obj.behavior_rngs,spec['behavior_rng_states']):rng.bit_generator.state=value
            states=state['envs']
        else:
            obj.behavior_rngs[0].bit_generator.state=state['behavior_rng'];obj.worker_source_counts[0]=state['source_counts'].copy()
            obj.episode_ids=list(range(obj.episodes+1,obj.episodes+count+1));obj.next_episode_id=obj.episodes+count+1
            states=[state['env']]+[None]*(count-1)
            for row in states[0].get('rows',[]):
                row.update(worker_id=0,episode=obj.episodes+1,training_steps=obj.steps-states[0]['step_count']+row['step'],collection_mode='legacy_before_import')
        try:obj.start(states)
        except BaseException:
            if obj.pool:obj.pool.close()
            raise
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
        if obj.sac.device.type=='cuda' and state.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
        return obj

    @torch.no_grad()
    def actions(self):
        obs=self.observations;nonempty=[i for i,o in enumerate(obs) if len(o['ids'])]
        actions=[np.zeros((len(o['ids']),2),np.float32) for o in obs]
        if nonempty:
            full,_=self.sac.actor(self.sac.pack([obs[i] for i in nonempty]));values=full.cpu().numpy()
            for j,w in enumerate(nonempty):actions[w]=values[j,obs[w]['ids']].copy()
        ex=self.cfg['exploration'];epsilon=ex['epsilon_start']+(ex['epsilon_end']-ex['epsilon_start'])*min(1.,self.steps/ex['decay_steps']);sources=[]
        for w,(o,a) in enumerate(zip(obs,actions)):
            kinds=[];rng=self.behavior_rngs[w]
            for k,u in enumerate(o['ids']):
                source='actor'
                if rng.random()<epsilon:
                    roll=rng.random()
                    if roll<ex['random_probability']:a[k]=rng.uniform(-1,1,2);source='random'
                    elif roll<ex['random_probability']+ex['greedy_probability']:
                        if not o['assigned_valid'][u]:raise RuntimeError('Missing assigned target')
                        delta=o['assigned_xy'][u]-o['xy'][u];a[k]=delta/max(self.env.max_distance,float(np.linalg.norm(delta)),1e-8);source='greedy'
                kinds.append(source);self.worker_source_counts[w][source]+=1
            sources.append(kinds)
        return actions,sources,epsilon

    def collect(self,vector_steps,output=None):
        completed=[]
        for _ in range(vector_steps):
            if self.stop_requested:break
            actions,sources,epsilon=self.timed('train_action_selection',self.actions,gpu=True)
            payload=[(a,s,epsilon,self.episode_ids[w]%self.cfg['trace_every_episodes']==0,dict(worker_id=w,episode=self.episode_ids[w],training_steps=self.steps+w+1)) for w,(a,s) in enumerate(zip(actions,sources))]
            results=self.timed('train_environment',self.pool.step,payload);reset=[]
            for w,(nxt,r,term,trunc,row,summary,rows) in enumerate(results):
                self.timed('replay_add',self.replay.add,self.observations[w],actions[w],r,nxt,term)
                self.steps+=1
                if self.steps>=self.cfg['sac']['learning_starts'] and len(self.replay.items)>=self.cfg['sac']['batch_size']:self.pending_updates+=1
                for event in row['safety_events']:
                    if output is not None:self.timed('train_event_io',append,output/'train_safety_events.jsonl',dict(event,training_steps=self.steps,policy_updates=self.updates,episode=self.episode_ids[w],worker_id=w,phase='train'))
                self.observations[w]=nxt
                if trunc:
                    self.episodes+=1
                    item=summary|dict(runtime_version=RUNTIME_VERSION,revision=self.cfg['revision'],episode=self.episode_ids[w],completed_episodes=self.episodes,worker_id=w,training_steps=self.steps,updates=self.updates,terminated=False,truncated=True,source_counts=self.worker_source_counts[w].copy(),epsilon=epsilon)
                    completed.append((item,rows));self.worker_source_counts[w]=dict(actor=0,greedy=0,random=0)
                    self.episode_ids[w]=self.next_episode_id;self.next_episode_id+=1;reset.append(w)
            # Replay above retains the physical pre-reset next observation.
            for w,ob in self.timed('train_reset',self.pool.reset,reset).items() if reset else []:self.observations[w]=ob
        return completed

    def learn(self):
        while self.pending_updates and not self.stop_requested:
            batch=self.timed('replay_sample',self.replay.sample,self.cfg['sac']['batch_size'])
            self.last_loss=self.timed('sac_update',self.sac.update,batch,gpu=True)
            self.updates+=1;self.pending_updates-=1;self.pending_losses.append(self.last_loss)

    def save(self,path):
        states=self.pool.states()
        state=dict(format=FORMAT,runtime_version=RUNTIME_VERSION,world=self.world,cfg=self.cfg,env=states[0],envs=states,
            sac=self.sac.state_dict(),replay=self.replay,torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if self.sac.device.type=='cuda' else None,
            parallel=dict(num_envs=self.num_envs,rollout_steps=self.rollout_steps,worker_seeds=self.worker_seeds,episode_ids=self.episode_ids,next_episode_id=self.next_episode_id,pending_updates=self.pending_updates,behavior_rng_states=[r.bit_generator.state for r in self.behavior_rngs],source_counts=self.worker_source_counts,update_to_data_ratio=1))
        for key in ['steps','updates','episodes','history','losses','evals','source_counts','last_loss','pending_losses','best_eval_score','best_eval_step']:state[key]=getattr(self,key)
        path=Path(path);tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',type=Path);p.add_argument('--steps',type=int,default=30000)
    p.add_argument('--num-envs',type=int);p.add_argument('--rollout-steps',type=int);p.add_argument('--seed',type=int)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--config',type=Path,default=HERE/'config_shared_oldest.yaml');p.add_argument('--env-config',type=Path,default=HERE/'environment.yaml')
    p.add_argument('--plot-every',type=int,default=300);p.add_argument('--checkpoint-every',type=int);p.add_argument('--timing-every',type=int,default=300);p.add_argument('--timing-sync-every',type=int,default=100)
    args=p.parse_args();torch.set_num_threads(1)
    if args.steps<=0 or args.plot_every<=0 or args.timing_every<=0 or args.timing_sync_every<0:p.error('Invalid step/timing count')
    if args.num_envs is not None and not 1<=args.num_envs<=16:p.error('num-envs must be1..16')
    if args.rollout_steps is not None and args.rollout_steps<=0:p.error('rollout-steps must be positive')
    if args.checkpoint_every is not None and args.checkpoint_every<=0:p.error('checkpoint-every must be positive')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True);previous=output/'resolved_config.json'
    if previous.exists() and json.loads(previous.read_text()).get('runtime_version')!=RUNTIME_VERSION:p.error('Use a NEW parallel output directory')
    if not args.resume and any(output.iterdir()):p.error('Output not empty; use --resume or a new directory')
    profiler=Profiler(device,args.timing_sync_every);trainer=None
    try:
        if args.resume:
            trainer=profiler.call('checkpoint_load',Trainer.load,args.resume,device,args.num_envs,args.rollout_steps)
            if args.seed is not None and args.seed!=trainer.cfg['seed']:p.error('Resume seed mismatch')
        else:
            cfg=configure_reward(yaml.safe_load(args.config.read_text()))
            if args.seed is not None:cfg['seed']=args.seed
            trainer=profiler.call('trainer_initialization',Trainer,load_config(args.env_config),cfg,device,args.num_envs or 4,args.rollout_steps or 1);trainer.profiler=profiler;trainer.start()
        trainer.profiler=profiler;profiler.start_steps=trainer.steps;profiler.start_updates=trainer.updates
        if args.steps%trainer.num_envs:p.error('Additional steps must be divisible by num-envs')
        for name in ['progress.jsonl','episodes.jsonl','eval.jsonl','losses.jsonl','train_safety_events.jsonl','eval_safety_events.jsonl']:
            f=output/name
            if f.exists():
                for line in reversed(f.read_text().splitlines()):
                    try:last=json.loads(line)
                    except ValueError:continue
                    if last['training_steps']>trainer.steps:p.error('Logs newer than checkpoint; use a new output directory')
                    break
        cfg=trainer.cfg;save_every=args.checkpoint_every or 30000
        sampling=dict(num_envs=trainer.num_envs,rollout_steps=trainer.rollout_steps,update_to_data_ratio=1,worker_seeds=trainer.worker_seeds,root_training_seed=cfg['seed'],plot_every=args.plot_every,checkpoint_every=save_every,schedule_revision='stepwise_v2')
        write_json(output/'resolved_config.json',dict(environment=trainer.world,training=cfg,runtime_version=RUNTIME_VERSION,parallel=sampling))
        for name in ['train_safety_events.jsonl','eval_safety_events.jsonl']:(output/name).touch(exist_ok=True)
        profiler.call('provenance_io',provenance,output,trainer,args)
        print(f'V10 parallel | {device} | {sampling} | additional transitions={args.steps} | output={output}',flush=True)
        def stop(signum,frame):trainer.stop_requested=True
        signal.signal(signal.SIGINT,stop)
        if hasattr(signal,'SIGTERM'):signal.signal(signal.SIGTERM,stop)
        end=trainer.steps+args.steps
        periods=dict(log=cfg['loss_log_every'],eval=cfg['eval_every'],plot=args.plot_every,save=save_every,timing=args.timing_every)
        due={k:(trainer.steps//v+1)*v for k,v in periods.items()};last_eval=None
        if trainer.steps==0:
            trainer.evaluate(output);last_eval=trainer.steps;profiler.call('training_plotting',training,trainer.history,trainer.losses,trainer.evals,output)
        while (trainer.steps<end or trainer.pending_updates) and not trainer.stop_requested:
            if trainer.pending_updates:trainer.learn()
            if trainer.stop_requested or trainer.steps>=end:break
            completed=trainer.collect(min(trainer.rollout_steps,(end-trainer.steps)//trainer.num_envs),output);trainer.learn()
            for summary,rows in completed:
                trainer.history.append(summary);profiler.call('train_episode_log_io',append,output/'episodes.jsonl',summary)
                if rows is not None:
                    folder=output/'episode_traces';folder.mkdir(exist_ok=True)
                    for row in rows:row.update(worker_id=summary['worker_id'],episode=summary['episode'])
                    with profiler.measure('train_trace_io'):
                        with gzip.open(folder/f"episode_{summary['episode']:06d}.json.gz",'wt',encoding='utf-8') as f:json.dump(rows,f,separators=(',',':'),allow_nan=False)
                print(f"[parallel] transitions={trainer.steps} updates={trainer.updates} worker={summary['worker_id']} episode={summary['episode']} R={summary['episode_reward']:.2f} Bmax={summary['mean_max_backlog']:.1f} dead={summary['death_count']} unsafe={summary['unsafe_check_count']}",flush=True)
            if trainer.steps>=due['log']:
                with profiler.measure('train_progress_log_io'):
                    if trainer.pending_losses:
                        loss={k:float(np.mean([r[k] for r in trainer.pending_losses])) for k in trainer.pending_losses[0]};loss.update(training_steps=trainer.steps,updates=trainer.updates)
                        trainer.losses.append(loss);append(output/'losses.jsonl',loss);trainer.pending_losses.clear()
                    status=dict(runtime_version=RUNTIME_VERSION,revision=cfg['revision'],training_steps=trainer.steps,updates=trainer.updates,completed_episodes=trainer.episodes,pending_updates=trainer.pending_updates,num_envs=trainer.num_envs,rollout_steps=trainer.rollout_steps,last_losses=trainer.last_loss,worker_episode_ids=trainer.episode_ids,worker_episode_steps=trainer.pool.episode_steps)
                    append(output/'progress.jsonl',status);write_json(output/'live_status.json',status)
            if trainer.steps>=due['eval'] and not trainer.stop_requested:trainer.evaluate(output);last_eval=trainer.steps
            if trainer.steps>=due['plot']:profiler.call('training_plotting',training,trainer.history,trainer.losses,trainer.evals,output)
            if trainer.steps>=due['save']:profiler.call('checkpoint_save',trainer.save,output/'checkpoint.pt')
            if trainer.steps>=due['timing']:profiler.flush(output,trainer.steps,trainer.updates,plot=bool(completed))
            for k,v in periods.items():
                while due[k]<=trainer.steps:due[k]+=v
        if not trainer.stop_requested and trainer.steps!=last_eval:trainer.evaluate(output)
        profiler.call('checkpoint_save',trainer.save,output/'checkpoint.pt');profiler.call('training_plotting',training,trainer.history,trainer.losses,trainer.evals,output)
        profiler.flush(output,trainer.steps,trainer.updates,plot=True,final=True)
        print(f'Saved parallel checkpoint | transitions={trainer.steps} updates={trainer.updates} update_debt={trainer.pending_updates}',flush=True)
    finally:
        if trainer is not None and trainer.pool is not None:trainer.pool.close()

if __name__=='__main__':main()
