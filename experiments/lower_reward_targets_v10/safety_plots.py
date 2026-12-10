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

def training_safety(history,evals,output):
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,key,title in [(axes[0,0],'death_count','Train actual deaths /episode'),(axes[0,1],'unsafe_check_count','Train unsafe return checks /episode')]:
        x=[r['training_steps'] for r in history];y=np.array([r.get(key,np.nan) for r in history],float)
        if x:
            ax.plot(x,y,alpha=.25,lw=.8,label='Per episode')
            sm=[float(np.mean(y[max(0,j-9):j+1][np.isfinite(y[max(0,j-9):j+1])])) if np.isfinite(y[max(0,j-9):j+1]).any() else np.nan for j in range(len(y))]
            ax.plot(x,sm,label='Trailing10 recorded episodes')
        ax.set_title(title)
    for ax,key,title in [(axes[1,0],'death_count','Eval actual deaths /episode'),(axes[1,1],'unsafe_check_count','Eval unsafe return checks /episode')]:
        for seed in sorted({r['seed'] for r in evals}):
            rr=[r for r in evals if r['seed']==seed];ax.plot([r['training_steps'] for r in rr],[r.get(key,np.nan) for r in rr],label=f'seed{seed}',marker='.',ms=2)
        ax.set_title(title)
    for ax in axes.flat:
        ax.set(xlabel='Training physical steps',ylabel='UAV events');ax.grid(alpha=.2)
        if ax.lines:ax.legend(fontsize=8)
    fig.suptitle('Safety over training and evaluation | missing legacy measurements remain gaps')
    fig.tight_layout();save(fig,Path(output)/'safety_curves.png')
