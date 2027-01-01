"""Bounded-output plots for merged training and actual evaluation traces."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

def save(fig,path):
    path=Path(path);tmp=path.with_suffix('.tmp.png');fig.savefig(tmp,dpi=130,bbox_inches='tight');plt.close(fig);tmp.replace(path)

def curves(t,out):
    safety(t,out)
    upper_reward_curves(t,out)
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for ax,key,title in [(axes[0,0],'upper_return','Upper episode reward'),(axes[0,1],'lower_return','Lower episode reward'),(axes[0,2],'mean_max_backlog','Training mean maximum backlog'),(axes[1,0],'death_count','Training actual depletion deaths'),(axes[1,1],'unsafe_check_count','Training unable-to-return events')]:
        rr=t.history
        if rr:ax.plot([r['episode'] for r in rr],[r[key] for r in rr],lw=.7)
        ax.set_title(title);ax.set_xlabel('Training episode')
    ax=axes[1,2]
    for seed in sorted({r['seed'] for r in t.evals}):
        rr=[r for r in t.evals if r['seed']==seed];ax.plot([r['training_episode'] for r in rr],[r['mean_max_backlog'] for r in rr],label=str(seed),marker='.',ms=2)
    ax.set(title='Eval mean maximum backlog',xlabel='Training episode');ax.legend(fontsize=7)
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.tight_layout();save(fig,out/'training_curves.png')
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,key,title in [(axes[0,0],'critic_loss','SAC critic'),(axes[0,1],'actor_loss','SAC actor'),(axes[1,0],'mappo_policy_loss','MAPPO policy'),(axes[1,1],'mappo_value_loss','MAPPO critic')]:
        rr=[r for r in t.losses if key in r];ax.plot([r['frames'] for r in rr],[r[key] for r in rr]);ax.set(title=title,xlabel='Training frames');ax.grid(alpha=.2)
    fig.tight_layout();save(fig,out/'loss_curves.png')

def evaluation(payload,out,home,radius,partition):
    upper_diagnostics(payload,out)
    from redraw_upper_eval import draw
    out=Path(out);rr=payload['rows'];sensors=np.array(payload['sensor_xy']);colors=plt.get_cmap('tab10').colors
    fig,axes=plt.subplots(2,2,figsize=(11,10))
    for ax,(start,end) in zip(axes.flat,[(1,20),(21,40),(41,60),(61,80)]):
        ax.scatter(*sensors.T,s=10,c='#66747f');ax.add_patch(Circle(home,partition,fill=False,ls='--',color='gray',alpha=.5));ax.scatter(*home,marker='*',s=90,c='crimson')
        for r in rr[start-1:end]:
            for u in r['action_ids']:
                a=r['position_before'][u];b=r['position_after'][u];ax.plot([a[0],b[0]],[a[1],b[1]],c=colors[u],lw=.8);ax.add_patch(Circle(b,radius,facecolor=colors[u],alpha=.035,edgecolor='none'))
            for u in r.get('returning_ids',[]):
                a=r['position_before'][u];b=r['position_after'][u];ax.plot([a[0],b[0]],[a[1],b[1]],c=colors[u],lw=.8,ls='--')
            for u in r['unsafe']+r['dead']:ax.scatter(*r['position_after'][u],marker='x',s=60,c='red')
        ax.set(title=f'All UAVs | physical steps{start}-{end}',xlim=(0,4000),ylim=(0,4000),aspect='equal');ax.grid(alpha=.15)
        if start>len(rr):ax.text(.5,.5,'Episode already ended',transform=ax.transAxes,ha='center')
    fig.tight_layout();save(fig,out/'trajectory_01_80.png')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    axes[0].plot([r['step'] for r in rr],[r['max_backlog'] for r in rr],label='Max');axes[0].plot([r['step'] for r in rr],[r['mean_backlog'] for r in rr],label='Mean');axes[0].set_title('Backlog through full evaluation')
    for key in sorted({k for r in rr for k in r['terms']}):axes[1].plot([r['step'] for r in rr],np.cumsum([r['terms'].get(key,0) for r in rr]),label=key)
    axes[1].set_title('Cumulative actual reward components')
    for ax in axes:ax.set_xlabel('Physical step');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();save(fig,out/'evaluation_metrics.png')
    frames=payload['frames'];fig,axes=plt.subplots(3,1,figsize=(13,7));prob=np.array([f['probabilities'] for f in frames]).T;roles=np.array([f['roles'] for f in frames]).T;soc=np.array([f['soc'] for f in frames]).T
    for ax,z,title in zip(axes,[prob,roles,soc],['Charging request probabilities','Actual allocated roles:0serve1wait2charge3dead','SOC at frame end']):ax.imshow(z,aspect='auto',origin='lower');ax.set_title(title);ax.set_ylabel('UAV ID')
    axes[-1].set_xlabel('Upper frame');fig.tight_layout();save(fig,out/'upper_requests.png')
    draw(payload,out,f'{out.parent.name} | {out.name}')
    from eval_extra import extra
    extra(payload,out)

def safety(t,out):
    fig,axes=plt.subplots(2,2,figsize=(12,7));styles=[('death_count','Actual depletion deaths','red'),('unsafe_check_count','Unable to return','orange'),('total','Total events','black')]
    def draw(ax,rr,xkey,title):
        for key,label,c in styles:
            y=[r.get('death_count',r.get('dead_count',0))+r.get('unsafe_check_count',r.get('unsafe_count',0)) if key=='total' else r.get(key,r.get('dead_count',0) if key=='death_count' else r.get('unsafe_count',0)) for r in rr];ax.plot([r[xkey] for r in rr],y,c=c,label=label,marker='.',ms=2,lw=.7)
        ax.set(title=title,xlabel='Training episode',ylabel='Events in one episode');ax.legend(fontsize=7);ax.grid(alpha=.2)
    draw(axes[0,0],t.history,'episode','Training: every completed episode')
    for ax,seed in zip([axes[0,1],axes[1,0],axes[1,1]],[1001,1002,1003]):draw(ax,[r for r in t.evals if r['seed']==seed],'training_episode',f'Actual evaluations seed{seed}')
    fig.tight_layout();save(fig,out/'safety_curves.png')
    # Aggregate exact event locations within episodes; episode limit may be1000 lower steps.
    import json
    length=t.cfg['episode_frames']*t.env.scene.low_steps_per_frame
    fig,axes=plt.subplots(2,1,figsize=(12,6))
    for ax,file,title in [(axes[0],'safety_events.jsonl','Training'),(axes[1],'eval_safety_events.jsonl','Evaluation')]:
        dead=np.zeros(length,int);unsafe=np.zeros(length,int);p=out/file
        if p.exists():
            for line in p.read_text().splitlines():
                if not line.strip():continue
                e=json.loads(line);i=e['episode_step']-1
                if 0<=i<length:(unsafe if e['type']=='unable_to_return' else dead)[i]+=1
        for y,label,c in [(dead,'Actual depletion deaths','red'),(unsafe,'Unable to return','orange'),(dead+unsafe,'Total events','black')]:ax.plot(np.arange(1,length+1),y,label=label,c=c,lw=.8)
        ax.set(title=title,xlabel='Physical step within episode',ylabel='Recorded event count');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();save(fig,out/'safety_by_step.png')


def upper_diagnostics(payload,out):
    overdue_diagnostics(payload,out)
    out=Path(out);frames=payload['frames'];fig,axes=plt.subplots(1,2,figsize=(13,4))
    keys=sorted({k for r in frames for k in r.get('upper_terms',{})})
    for key in keys:
        values=[r.get('upper_terms',{}).get(key,0.) for r in frames]
        if np.any(values):axes[0].plot(np.arange(1,len(frames)+1),np.cumsum(values),label=key)
    axes[0].set(title='Upper cumulative reward components',xlabel='Upper frame');axes[0].legend(fontsize=6)
    runs=[];rows=payload['rows']
    for u in range(6):
        current=0
        for row in rows:
            if u in row['action_ids']:current+=1
            elif current:runs.append(current);current=0
        if current:runs.append(current)
    if runs:
        lengths,counts=np.unique(runs,return_counts=True);axes[1].bar(lengths,counts,width=5)
    axes[1].set(title='Consecutive service windows (last run may be censored)',xlabel='Physical steps',ylabel='Number of runs')
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();save(fig,out/'upper_reward_service_windows.png')


def overdue_diagnostics(payload,out):
    frames=payload['frames'];x=np.arange(1,len(frames)+1)
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    keys=sorted({k for f in frames for k in f['upper_terms']})
    for k in keys:
        y=np.array([f['upper_terms'].get(k,0.) for f in frames])
        if np.any(y):axes[0,0].plot(x,y,label=k,lw=.8)
    axes[0,0].set(title='Actual upper reward components per frame',xlabel='Upper frame')
    axes[0,0].legend(fontsize=6)
    for key,label in [('raw_bonus','Before frame cap'),('paid_bonus','Actually paid')]:
        axes[0,1].plot(x,[f['upper_overdue'][key] for f in frames],label=label,lw=.9)
    axes[0,1].axhline(frames[0]['upper_overdue']['frame_cap'],color='gray',ls=':',lw=.8)
    axes[0,1].set(title='Overdue renewal reward (final upper units)',xlabel='Upper frame')
    axes[0,1].legend(fontsize=7)
    rr=payload['rows']
    axes[1,0].plot([r['step'] for r in rr],[r['upper_overdue']['max_age_before_service_sec']/60 for r in rr],label='Maximum age')
    axes[1,0].axhline(frames[0]['upper_overdue']['tau_sec']/60,color='gray',ls='--',label='Overdue threshold')
    axes[1,0].set(title='Sensor age before collection',xlabel='Physical step',ylabel='Minutes')
    axes[1,0].legend(fontsize=7)
    from upper_overdue import reward_statistics
    stats=reward_statistics(frames);active=[k for k in keys if stats[k]['mean_absolute']>0]
    axes[1,1].barh(active,[stats[k]['absolute_share']*100 for k in active])
    axes[1,1].set(title='Absolute reward contributions',xlabel='Share of sum of absolute terms (%)')
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.tight_layout();save(fig,Path(out)/'upper_overdue_reward.png')


def upper_reward_curves(t,out):
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    rr=t.history
    keys=['serving','collection','overdue_renewal','frame_mean_system_max_post','dead']
    for k in keys:
        selected=[r for r in rr if k in r.get('upper_reward_statistics',{})]
        if selected:axes[0,0].plot([r['episode'] for r in selected],[r['upper_reward_statistics'][k]['mean'] for r in selected],label=k,lw=.7)
    axes[0,0].set(title='Training mean upper reward components per frame',xlabel='Training episode')
    if rr:axes[0,0].legend(fontsize=6)
    for ax,key,title in [(axes[0,1],'nonzero_fraction','Fraction of frames receiving overdue bonus'),(axes[1,0],'absolute_share','Overdue bonus: absolute reward share')]:
        selected=[r for r in rr if 'overdue_renewal' in r.get('upper_reward_statistics',{})]
        ax.plot([r['episode'] for r in selected],[100*r['upper_reward_statistics']['overdue_renewal'][key] for r in selected],lw=.8)
        ax.set(title=title,xlabel='Training episode',ylabel='%')
    for seed in sorted({r['seed'] for r in t.evals}):
        selected=[r for r in t.evals if r['seed']==seed and 'upper_reward_statistics' in r]
        axes[1,1].plot([r['training_episode'] for r in selected],[r['upper_reward_statistics']['overdue_renewal']['mean'] for r in selected],label=str(seed),lw=.8)
    axes[1,1].set(title='Evaluation overdue bonus per frame',xlabel='Training episode')
    if t.evals:axes[1,1].legend(fontsize=7)
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.tight_layout();save(fig,Path(out)/'upper_reward_curves.png')
