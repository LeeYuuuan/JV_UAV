"""Flat wall-clock stage profiling; never consumes training random numbers."""
from pathlib import Path
from collections import deque
from contextlib import contextmanager
from datetime import datetime,timezone
import json,time,math
import torch

VERSION='v10_parallel_timing_v1'
class Profiler:
    def __init__(self,device='cpu',sync_every=100):
        self.device=torch.device(device);self.sync_every=sync_every
        self.started=time.perf_counter();self.session_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        self.started_utc=datetime.now(timezone.utc).isoformat();self.stats={};self.active=False
        self.start_steps=None;self.start_updates=None

    def add(self,name,elapsed,synced=False):
        s=self.stats.setdefault(name,dict(count=0,seconds=0.,max_seconds=0.,recent=deque(maxlen=1024),cuda_sync_samples=0,cuda_sync_seconds=0.))
        s['count']+=1;s['seconds']+=elapsed;s['max_seconds']=max(s['max_seconds'],elapsed);s['recent'].append(elapsed)
        if synced:s['cuda_sync_samples']+=1;s['cuda_sync_seconds']+=elapsed

    @contextmanager
    def measure(self,name,gpu=False):
        if self.active:raise RuntimeError('Nested timing blocks would double-count wall time')
        count=self.stats.get(name,{}).get('count',0)
        sync=gpu and self.device.type=='cuda' and self.sync_every>0 and count%self.sync_every==0
        if sync:
            before=time.perf_counter();torch.cuda.synchronize(self.device);self.add('profiler_presync_wait',time.perf_counter()-before)
        started=time.perf_counter();self.active=True
        try:yield
        finally:
            try:
                if sync:torch.cuda.synchronize(self.device)
            finally:
                self.add(name,time.perf_counter()-started,synced=sync);self.active=False

    def call(self,name,function,*args,gpu=False,**kwargs):
        with self.measure(name,gpu):return function(*args,**kwargs)

    def snapshot(self,steps,updates):
        wall=time.perf_counter()-self.started;stages={}
        for name,s in self.stats.items():
            recent=sorted(s['recent']);p95=recent[min(len(recent)-1,math.ceil(.95*len(recent))-1)]
            stages[name]=dict(count=s['count'],seconds=s['seconds'],mean_ms=s['seconds']/s['count']*1000,max_ms=s['max_seconds']*1000,
                recent_mean_ms=sum(recent)/len(recent)*1000,recent_p95_ms=p95*1000,recent_sample_count=len(recent),wall_share_percent=100*s['seconds']/wall,
                cuda_sync_samples=s['cuda_sync_samples'],cuda_sync_mean_ms=s['cuda_sync_seconds']/s['cuda_sync_samples']*1000 if s['cuda_sync_samples'] else None)
        measured=sum(s['seconds'] for s in stages.values());newsteps=steps-(self.start_steps if self.start_steps is not None else steps);newupdates=updates-(self.start_updates if self.start_updates is not None else updates)
        collect=sum(v['seconds'] for k,v in stages.items() if k in ('train_reset','train_observation','train_action_selection','train_environment','replay_add'))
        learner=sum(v['seconds'] for k,v in stages.items() if k in ('replay_sample','sac_update'))
        hot=collect+learner
        return dict(runtime_version=VERSION,session_id=self.session_id,started_utc=self.started_utc,device=str(self.device),cuda_sync_every=self.sync_every,
            scope='Current invocation only; earlier profiling sessions are retained in timing_sessions and aggregated separately.',training_steps=steps,updates=updates,
            start_training_steps=self.start_steps,start_updates=self.start_updates,new_training_steps=newsteps,new_updates=newupdates,
            sufficient_update_sample=newupdates>=1000,
            wall_seconds=wall,measured_seconds=measured,unattributed_seconds=max(0.,wall-measured),stages=stages,
            collection_seconds=collect,learner_seconds=learner,hot_path_learner_share_percent=100*learner/hot if hot else None,
            collection_only_parallel_speedup_bound_2env=hot/(learner+collect/2) if hot else None,
            collection_only_parallel_speedup_bound_4env=hot/(learner+collect/4) if hot else None,
            bound_assumptions='Optimistic: all collection work parallelizes perfectly, learner unchanged, no IPC/synchronization overhead; excludes eval/IO. Not a measured speedup.',
            new_steps_per_wall_second=newsteps/wall,new_updates_per_wall_second=newupdates/wall,
            notes='Wall stages are exclusive. CUDA stages synchronize before/after every Nth call only; recent p95 uses last1024 calls. Profiler pre-sync wait is separate.')

    def flush(self,output,steps,updates,plot=False,final=False):
        output=Path(output);started=time.perf_counter();snapshot=self.snapshot(steps,updates);snapshot['final']=final
        folder=output/'timing_sessions';folder.mkdir(exist_ok=True)
        def write(path,value):
            tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
        write(folder/(self.session_id+'.json'),snapshot)
        sessions=[]
        for f in folder.glob('*.json'):
            try:sessions.append(json.loads(f.read_text(encoding='utf-8')))
            except (OSError,ValueError):continue
        aggregate={}
        for session in sessions:
            for name,s in session['stages'].items():
                a=aggregate.setdefault(name,dict(seconds=0.,count=0));a['seconds']+=s['seconds'];a['count']+=s['count']
        wall=sum(s['wall_seconds'] for s in sessions)
        for a in aggregate.values():a.update(mean_ms=a['seconds']/a['count']*1000,wall_share_percent=100*a['seconds']/wall)
        snapshot['all_beta_sessions']=dict(count=len(sessions),wall_seconds=wall,new_training_steps=sum(s['new_training_steps'] for s in sessions),new_updates=sum(s['new_updates'] for s in sessions),stages=aggregate)
        write(output/'timing_summary.json',snapshot)
        with (output/'timing.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(snapshot,separators=(',',':'),allow_nan=False)+'\n');f.flush()
        if plot:self.plot(snapshot,output/'timing_breakdown.png')
        self.add('profiler_reporting',time.perf_counter()-started)
        action=snapshot['stages'].get('train_action_selection',{}).get('mean_ms',0);env=snapshot['stages'].get('train_environment',{}).get('mean_ms',0);update=snapshot['stages'].get('sac_update',{}).get('mean_ms',0)
        print(f"  timing | action={action:.2f}ms env={env:.2f}ms SAC={update:.2f}ms | learner/hot={snapshot['hot_path_learner_share_percent'] or 0:.1f}% | session={snapshot['wall_seconds']/60:.1f}m",flush=True)

    @staticmethod
    def plot(snapshot,path):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        stages=snapshot['stages'];selected=sorted(stages,key=lambda k:stages[k]['seconds'],reverse=True)[:14]
        fig,axes=plt.subplots(1,2,figsize=(14,6))
        if selected:
            axes[0].barh(selected,[stages[k]['wall_share_percent'] for k in selected]);axes[0].invert_yaxis();axes[0].set(xlabel='Share of session wall time / %',title='Largest exclusive stages')
        hot=['train_action_selection','train_environment','replay_sample','sac_update'];present=[k for k in hot if k in stages]
        axes[1].barh(present,[stages[k]['mean_ms'] for k in present]);axes[1].invert_yaxis();axes[1].set(xlabel='Mean wall time per call /ms',title='Sampling and learning cost')
        for ax in axes:ax.grid(axis='x',alpha=.2)
        status='steady-sample eligible' if snapshot['sufficient_update_sample'] else 'short sample: fewer than1000 new updates'
        fig.suptitle(f"V10 parallel profiling | {snapshot['device']} | CUDA sync every{snapshot['cuda_sync_every']} calls\n{status}")
        fig.tight_layout();path=Path(path);tmp=path.with_suffix('.tmp.png');fig.savefig(tmp,dpi=140,bbox_inches='tight');plt.close(fig);tmp.replace(path)
