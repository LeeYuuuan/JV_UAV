"""Server entry point for the independent displacement-service-rotation experiment."""
from pathlib import Path
import argparse
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import random
import sys
import time
import zipfile
import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from jv_uav.config import load_config
from environment import Environment
from agent import SAC, Replay
from plots import training, evaluation
from safety_diagnostics import VERSION as DIAGNOSTICS_VERSION, summarize_safety
from timing import Profiler, VERSION as RUNTIME_VERSION
from contextlib import nullcontext

FORMAT = 'displacement_reward_targets_v10_parallel_v1'


def configure_reward(cfg, *, resume=False, energy_mode=None, gamma=None, target_mode=None, **overrides):
    """Fresh replay for a reward change; omitted resume options restore saved values."""
    cfg = copy.deepcopy(cfg)
    if target_mode is not None:
        if resume and cfg['target_mode']!=target_mode:
            raise ValueError('target mode cannot change on resume; use a fresh run')
        cfg['target_mode']=target_mode
        cfg['target_count']=1 if target_mode=='shared_oldest' else cfg['unique_target_count']
    if gamma is not None:
        if resume and cfg['sac']['gamma'] != gamma:
            raise ValueError('resume gamma mismatch; start a fresh run')
        cfg['sac']['gamma']=gamma
    for key,value in overrides.items():
        if value is None:
            continue
        if key not in cfg['reward']:
            raise ValueError(f'unknown reward option {key}')
        saved=cfg['reward'][key]
        equal=(saved==value if isinstance(value,str) else math.isclose(float(saved),value,rel_tol=0,abs_tol=1e-12))
        if resume and not equal:
            raise ValueError(f'resume reward mismatch: {key}={saved}, requested {value}; start a fresh run')
        cfg['reward'][key]=value
    saved_mode=cfg.get('energy_mode', 'real')
    if energy_mode is not None:
        if resume and saved_mode != energy_mode:
            raise ValueError('energy mode cannot change on resume; start a new run')
        saved_mode=energy_mode
    cfg['energy_mode']=saved_mode
    cfg['revision']=FORMAT+'_'+cfg['target_mode']+'_'+cfg['reward']['variant']+'_g'+str(cfg['sac']['gamma']).replace('.','')+'_'+saved_mode
    return cfg


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def append(path, data):
    with Path(path).open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
        stream.flush()


def validate(cfg, world):
    if cfg.get('energy_mode') not in ('real','none'):
        raise ValueError('energy_mode must be real or none')
    for name in ('episode_steps','dispatch_every','check_every','total_steps','eval_every','save_every',
                 'loss_log_every','trace_every_episodes','target_count'):
        if type(cfg[name]) is not int or cfg[name]<=0:
            raise ValueError(f'{name} must be a positive integer')
    if cfg['check_every']%cfg['dispatch_every'] or cfg['episode_steps']%cfg['check_every']:
        raise ValueError('dispatch/check/episode periods must align')
    n = world['uavs']['count']
    if cfg.get('target_mode') not in ('unique_per_uav','shared_oldest'):
        raise ValueError('unknown target mode')
    if cfg['target_mode']=='shared_oldest' and cfg['target_count']!=1:
        raise ValueError('shared mode must expose exactly one target token')
    if cfg['target_mode']=='unique_per_uav' and cfg['target_count']<n:
        raise ValueError('unique target count must cover the fleet')
    if not 1<=cfg['service_count_min']<=cfg['service_count_max']<=n:
        raise ValueError('invalid service counts')
    if cfg['charging_slots'] is not None and not 1<=cfg['charging_slots']<=n:
        raise ValueError('invalid charging slots')
    rw=cfg['reward']
    if rw['cost_mode'] not in ('max','pnorm'):
        raise ValueError('cost_mode must be max or pnorm')
    for name in ('backlog_reference_packets','potential_distance_scale_m','cost_p','pnorm_p'):
        if not math.isfinite(rw[name]) or rw[name]<=0:
            raise ValueError(f'invalid {name}')
    if rw['cost_p']<1 or rw['pnorm_p']<1 or not math.isfinite(rw['potential_beta']) or rw['potential_beta']<0:
        raise ValueError('invalid cost exponent or potential coefficient')
    if rw['variant'] not in ('max_collect_discounted','collect_difference'):
        raise ValueError('unknown reward variant')
    if rw['cost_mode'] != 'max':
        raise ValueError('these two variants use maximum backlog, not the old P8 cost')
    if not math.isfinite(rw['collection_weight']) or rw['collection_weight']<0:
        raise ValueError('collection_weight must be finite and nonnegative')
    if any(key in rw for key in ('target_bonus','auxiliary_max','auxiliary_reference_packets')):
        raise ValueError('legacy target/auxiliary bonuses are not allowed in v9')
    if cfg['age_scale_sec']<=0 or cfg['reward']['return_distance_scale_m']<=0:
        raise ValueError('invalid normalization scale')
    if cfg['reward']['energy_deficit_scale_soc']<=0 or cfg['reward']['energy_deficit_weight']<0:
        raise ValueError('invalid linear energy-deficit settings')
    sac = cfg['sac']
    if not 0<sac['gamma']<1 or sac['hidden']%sac['heads']:
        raise ValueError('invalid gamma or attention dimensions')
    if not 0<sac['batch_size']<=sac['replay_capacity']:
        raise ValueError('invalid replay batch size')
    ex = cfg['exploration']
    if not 0<=ex['epsilon_end']<=ex['epsilon_start']<=1 or ex['decay_steps']<=0:
        raise ValueError('invalid epsilon schedule')
    if min(ex['random_probability'],ex['greedy_probability'])<0 or ex['random_probability']+ex['greedy_probability']>1:
        raise ValueError('invalid behavior mixture')


class Trainer:
    def __init__(self, world, cfg, device):
        self.world, self.cfg = copy.deepcopy(world), copy.deepcopy(cfg)
        validate(cfg,world)
        seed = cfg['seed']
        random.seed(seed); np.random.seed(seed);torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        self.env = Environment(world,cfg,seed)
        self.sac = SAC(self.env,cfg['sac'],device)
        self.replay = Replay(cfg['sac']['replay_capacity'],seed+100)
        self.behavior_rng = np.random.default_rng(seed+200)
        self.steps = self.updates = self.episodes = 0
        self.history, self.losses, self.evals = [], [], []
        self.pending_losses = []
        self.source_counts = dict(actor=0,greedy=0,random=0)
        self.last_loss = {}
        self.best_eval_score=float('inf')
        self.best_eval_step=0
        self.profiler=None

    def timed(self,name,function,*args,gpu=False,**kwargs):
        if self.profiler is None:return function(*args,**kwargs)
        return self.profiler.call(name,function,*args,gpu=gpu,**kwargs)

    def behavior(self, obs):
        action = self.sac.act(obs)
        ex = self.cfg['exploration']
        epsilon = ex['epsilon_start']+(ex['epsilon_end']-ex['epsilon_start'])*min(1.,self.steps/ex['decay_steps'])
        sources = []
        for k,i in enumerate(obs['ids']):
            source = 'actor'
            if self.behavior_rng.random()<epsilon:
                roll = self.behavior_rng.random()
                if roll<ex['random_probability']:
                    action[k] = self.behavior_rng.uniform(-1,1,2);source='random'
                elif roll<ex['random_probability']+ex['greedy_probability']:
                    if not obs['assigned_valid'][i]:
                        raise RuntimeError('serving UAV has no assigned target')
                    delta=obs['assigned_xy'][i]-obs['xy'][i]
                    action[k]=delta/max(self.env.max_distance,float(np.linalg.norm(delta)),1e-8)
                    source='greedy'
            sources.append(source);self.source_counts[source]+=1
        return action,sources,epsilon

    def save(self,path):
        state = dict(format=FORMAT,runtime_version=RUNTIME_VERSION,diagnostics_version=DIAGNOSTICS_VERSION,world=self.world,cfg=self.cfg,env=self.env.state_dict(),
                     sac=self.sac.state_dict(),replay=self.replay,behavior_rng=self.behavior_rng.bit_generator.state,
                     torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if self.sac.device.type=='cuda' else None)
        for key in ('steps','updates','episodes','history','losses','evals','source_counts','last_loss','pending_losses',
                    'best_eval_score','best_eval_step'):
            state[key]=getattr(self,key)
        path=Path(path);tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)

    @classmethod
    def load(cls,path,device):
        state=torch.load(path,map_location='cpu',weights_only=False)
        if state.get('format')!=FORMAT:raise ValueError('checkpoint belongs to another experiment')
        if 'replay' not in state:raise ValueError('policy snapshots are for evaluation; resume from checkpoint.pt')
        obj=cls(state['world'],state['cfg'],device)
        obj.env.load_state_dict(state['env']);obj.sac.load_state_dict(state['sac'])
        obj.replay=state['replay'];obj.behavior_rng.bit_generator.state=state['behavior_rng']
        for key in ('steps','updates','episodes','history','losses','evals','source_counts','last_loss','pending_losses',
                    'best_eval_score','best_eval_step'):
            setattr(obj,key,state[key])
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
        if obj.sac.device.type=='cuda' and state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
        return obj

    def evaluate(self,output):
        results=[]
        for seed in self.cfg['eval_seeds']:
            env=self.timed('eval_initialization',Environment,self.world,self.cfg,seed)
            probes=[]
            for _ in range(self.cfg['episode_steps']):
                obs=self.timed('eval_observation',env.observation)
                if env.step_count<80:probes.append(dict(step=env.step_count+1,**self.timed('eval_action_diagnostics',self.sac.diagnostics,obs,gpu=True)))
                action=self.timed('eval_actor_inference',self.sac.act,obs,deterministic=True,gpu=True)
                row=self.timed('eval_environment',env.step,action)[4]
                for event in row['safety_events']:
                    self.timed('eval_log_io',append,output/'eval_safety_events.jsonl',dict(event,training_steps=self.steps,updates=self.updates,seed=seed,phase='eval'))
            summary=self.timed('eval_summary',env.summary) | dict(runtime_version=RUNTIME_VERSION,seed=seed,training_steps=self.steps,updates=self.updates,
                                         revision=self.cfg['revision'],policy='actor_mean_only')
            self.evals.append(summary)
            results.append(summary)
            folder=output/f'eval_{self.steps:08d}'/f'seed_{seed}'
            folder.mkdir(parents=True,exist_ok=True)
            self.timed('eval_log_io',write_json,folder/'summary.json',summary)
            with self.profiler.measure('eval_trace_io') if self.profiler else nullcontext():
                with gzip.open(folder/'trace.json.gz','wt',encoding='utf-8',compresslevel=5) as stream:
                    json.dump(dict(sensor_xy=env.sensor_xy.tolist(),rows=env.rows,action_distribution=probes),stream,separators=(',',':'),allow_nan=False)
            self.timed('eval_plotting',evaluation,env,folder)
            self.timed('eval_log_io',append,output/'eval.jsonl',summary)
            print(f"  eval seed={seed} R={summary['episode_reward']:.2f} Bmax(mean/worst)={summary['mean_max_backlog']:.1f}/{summary['worst_max_backlog']:.1f} coverage={summary['coverage_fraction']:.1%} serving={summary['mean_serving']:.2f} dead={summary['death_count']} unsafe={summary['unsafe_check_count']}",flush=True)
        score=float(np.mean([r['mean_max_backlog'] for r in results]))
        def policy_snapshot(path):
            path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
            state=dict(format=FORMAT,runtime_version=RUNTIME_VERSION,world=self.world,cfg=self.cfg,steps=self.steps,updates=self.updates,
                       sac={'actor':self.sac.actor.state_dict()},evaluation_score=score,
                       selection_metric='mean of evaluation seeds time-average maximum backlog')
            temporary=path.with_suffix('.tmp');torch.save(state,temporary);temporary.replace(path)
        self.timed('policy_snapshot_io',policy_snapshot,output/'policy_latest.pt')
        if score<self.best_eval_score:
            self.best_eval_score,self.best_eval_step=score,self.steps
            self.timed('policy_snapshot_io',policy_snapshot,output/'policy_best.pt')
            write_json(output/'best_eval.json',dict(training_steps=self.steps,mean_max_backlog=score,
                       revision=self.cfg['revision'],metric='mean of evaluation seeds time-average maximum backlog'))
        if self.steps and self.steps%30000==0:
            self.timed('policy_snapshot_io',policy_snapshot,output/'policy_snapshots'/f'policy_{self.steps:08d}.pt')


def provenance(output,trainer,args):
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder=output/'provenance'/stamp;folder.mkdir(parents=True)
    sources=sorted(HERE.glob('*.py'))+sorted(HERE.glob('*.yaml'))+sorted(HERE.glob('*.md'))+sorted(HERE.glob('BASELINE_MANIFEST.json'))+sorted(HERE.glob('LOGGING_MANIFEST.json'))+sorted(HERE.glob('TIMING_MANIFEST.json'))+sorted(HERE.glob('PARALLEL_MANIFEST.json'))+sorted((ROOT/'src/jv_uav').rglob('*.py'))
    manifest={}
    with zipfile.ZipFile(folder/'source.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for source in sources:
            name=source.relative_to(ROOT).as_posix();data=source.read_bytes()
            manifest[name]=hashlib.sha256(data).hexdigest();archive.writestr(name,data)
    write_json(folder/'manifest.json',dict(runtime_version=RUNTIME_VERSION,diagnostics_version=DIAGNOSTICS_VERSION,revision=trainer.cfg['revision'],checkpoint_format=FORMAT,files_sha256=manifest,
               arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
               torch=torch.__version__,device=str(trainer.sac.device),starting_steps=trainer.steps,
               description='V10 parallel CPU collectors, batched actor, one serial SAC learner, unchanged update/data ratio1 and reward/network.'))
    write_json(folder/'resolved_config.json',dict(environment=trainer.world,training=trainer.cfg,runtime_version=RUNTIME_VERSION,parallel=dict(num_envs=trainer.num_envs,rollout_steps=trainer.rollout_steps,worker_seeds=trainer.worker_seeds,update_to_data_ratio=1)))

