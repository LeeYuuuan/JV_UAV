"""Death/safety event markers, whole-eval maps and whole-training curves."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from safety_diagnostics import events_for_row,summarize_safety

STYLES={'serving_depletion':('X','#c62828','Service energy depletion'),
        'return_depletion':('X','#6a1b9a','Return energy depletion'),
        'unsafe_return_check':('D','#d18a00','Unsafe return check (alive)')}

def save(fig,path):
    path=Path(path);tmp=path.with_suffix('.tmp.png');fig.savefig(tmp,dpi=140,bbox_inches='tight');plt.close(fig);tmp.replace(path)

def mark_events(ax,rows,step_seconds=60.,check_every=20,map_size=None):
    label_counts={}
    for row in rows:
        for event in events_for_row(row,step_seconds,check_every):
            marker,color,_=STYLES[event['event_type']];x,y=event['position_m'];actual=event['actual_death']
            ax.scatter(x,y,marker=marker,s=95 if actual else 65,facecolors=color if actual else 'none',edgecolors=color,linewidths=1.5,zorder=12,clip_on=False)
            u=event['uav_id'];cell=(int(x//80),int(y//80));count=label_counts.get(cell,0);label_counts[cell]=count+1
            offset=(10+7*(u%2),10+10*(u%3)+12*count)
            if map_size is not None:
                offset=((-abs(offset[0])-5) if x>map_size-300 else offset[0],(-abs(offset[1])-5) if y>map_size-300 else offset[1])
            ax.annotate(f"U{u}@{event['episode_step']}"+(' DEAD' if actual else ' unsafe'),(x,y),xytext=offset,textcoords='offset points',fontsize=7,color=color,ha='right' if offset[0]<0 else 'left',
                        arrowprops=dict(arrowstyle='-',color=color,lw=.6),zorder=13)

def legend_handles():
    return [Line2D([0],[0],marker=m,ls='',markerfacecolor='none' if k=='unsafe_return_check' else c,markeredgecolor=c,markersize=7,label=label) for k,(m,c,label) in STYLES.items()]

def evaluation_safety(env,output):
    output=Path(output);rows=env.rows;dt=float(env.world['time']['low_step_sec']);period=env.cfg['check_every']
    events=[e for r in rows for e in events_for_row(r,dt,period)];summary=summarize_safety(rows,dt,period)
    tmp=output/'safety_events.tmp';tmp.write_text(json.dumps(dict(summary=summary,events=events),indent=2),encoding='utf-8');tmp.replace(output/'safety_events.json')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    axes[0].scatter(*env.sensor_xy.T,s=10,color='#77838c',alpha=.7);axes[0].scatter(*env.home,marker='*',s=140,color='#b83354')
    mark_events(axes[0],rows,dt,period,env.size)
    axes[0].set(xlim=(0,env.size),ylim=(0,env.size),aspect='equal',xlabel='East /m',ylabel='North /m',title=f'Event locations | full {len(rows)}-step evaluation')
    axes[0].legend(handles=legend_handles(),fontsize=7,loc='upper left')
    for kind in STYLES:
        count=[sum(e['event_type']==kind and e['episode_step']==r['step'] for e in events) for r in rows]
        axes[1].step([r['step'] for r in rows],np.cumsum(count),where='post',label=STYLES[kind][2],color=STYLES[kind][1])
    axes[1].set(xlabel='Physical step',ylabel='Cumulative UAV events',title='Actual deaths and unsafe checks counted separately');axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.15)
    fig.suptitle(f"Actual deaths: {summary['death_count']} | unsafe checks: {summary['unsafe_check_count']} | markers precede home reset")
    fig.tight_layout();save(fig,output/'safety_events.png')


def safety_series(history, evals, episode_steps=300):
    def record(r, evaluation=False):
        dead=r.get('death_count');unsafe=r.get('unsafe_check_count')
        return dict(training_episode=r['training_steps']/episode_steps if evaluation else r.get('episode',r['training_steps']/episode_steps),
                    training_steps=r['training_steps'],seed=r.get('seed'),worker_id=r.get('worker_id'),
                    dead=dead,unsafe_return=unsafe,total=None if dead is None or unsafe is None else dead+unsafe,
                    terminated=r.get('terminated'),truncated=r.get('truncated'))
    return dict(training=[record(r) for r in history],evaluation=[record(r,True) for r in evals])


def event_step_counts(events, length):
    dead=np.zeros(length,dtype=int);unsafe=np.zeros(length,dtype=int)
    for e in events:
        step=int(e['episode_step'])
        if not 1<=step<=length:raise ValueError('Safety event outside physical episode')
        (dead if e['actual_death'] else unsafe)[step-1]+=1
    return dict(dead=dead.tolist(),unsafe_return=unsafe.tolist(),total=(dead+unsafe).tolist())


def training_safety(history,evals,output):
    output=Path(output);cfgpath=output/'resolved_config.json'
    cfg=json.loads(cfgpath.read_text(encoding='utf-8'))['training'] if cfgpath.exists() else {}
    length=cfg.get('episode_steps',300);series=safety_series(history,evals,length)
    styles=[('dead','#c62828','Actual deaths','o'),('unsafe_return','#d18a00','Unable to return','s'),('total','#252525','Total events','x')]
    seeds=sorted({r['seed'] for r in evals});n=1+len(seeds);cols=2;rows=max(1,(n+1)//2)
    fig,axes=plt.subplots(rows,cols,figsize=(13,3.6*rows),squeeze=False)
    def draw(ax,records,title):
        records=sorted(records,key=lambda r:r['training_episode'])
        for key,color,label,marker in styles:
            vals=[np.nan if r[key] is None else r[key] for r in records]
            ax.plot([r['training_episode'] for r in records],vals,color=color,label=label,marker=marker,ms=3 if key=='total' else 2,lw=1.1,alpha=.85)
        ax.set(title=title,xlabel='Training episode',ylabel='UAV events per episode');ax.set_ylim(bottom=-.15);ax.grid(alpha=.2);ax.legend(fontsize=8)
    draw(axes.flat[0],series['training'],'Training | each completed episode, including time-limit truncations')
    for ax,seed in zip(list(axes.flat)[1:],seeds):draw(ax,[r for r in series['evaluation'] if r['seed']==seed],f'Evaluation seed{seed} | each actual eval episode')
    for ax in list(axes.flat)[n:]:ax.set_visible(False)
    fig.suptitle('Dead / unable to return / total | missing legacy counts remain gaps\nTotal counts events, not unique UAVs; time-limit truncation alone is not a death',fontsize=11)
    fig.tight_layout();save(fig,output/'safety_curves.png')
    # Logs retain all events, even for episodes without saved full trajectories.
    step_data={};fig,axes=plt.subplots(2,1,figsize=(12,7))
    for ax,phase,records,filename in [(axes[0],'training',series['training'],'train_safety_events.jsonl'),(axes[1],'evaluation',series['evaluation'],'eval_safety_events.jsonl')]:
        path=output/filename;events=[]
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                if line.strip():events.append(json.loads(line))
        counts=event_step_counts(events,length);step_data[phase]=dict(recorded_events=len(events),complete_episode_summaries=sum(r['dead'] is not None for r in records),counts=counts,event_log_present=path.exists())
        for key,color,label,marker in styles:
            ax.plot(np.arange(1,length+1),counts[key],color=color,label=label,lw=1.1,marker=marker,ms=2,alpha=.85)
        ax.set(xlim=(1,length),xlabel='Physical step within episode',ylabel='Total recorded UAV events',title=f'{phase.title()} | event log totals at each physical step (1-{length})');ax.set_ylim(bottom=-.15);ax.grid(alpha=.2);ax.legend(fontsize=8)
        if not path.exists():ax.text(.5,.5,'Event log unavailable; counts cannot be reconstructed',transform=ax.transAxes,ha='center')
    fig.suptitle('Recorded-event distribution | includes ongoing-episode events already logged\nTraining and evaluation have separate sample sizes; historical missing events are not reconstructed',fontsize=11)
    fig.tight_layout();save(fig,output/'safety_by_step.png')
    payload=dict(version='safety_episode_v2',episode_steps=length,total_definition='dead + unsafe_return event counts; not distinct UAVs',series=series,by_physical_step=step_data)
    tmp=output/'safety_statistics.tmp';tmp.write_text(json.dumps(payload,separators=(',',':'),allow_nan=False),encoding='utf-8');tmp.replace(output/'safety_statistics.json')
