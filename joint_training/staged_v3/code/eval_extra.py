"""Full-eval upper serving-only graph and real300-step lower trajectories."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

def extra(payload,out):
    out=Path(out);rows=payload['rows'];frames=payload['frames'];colors=plt.get_cmap('tab10').colors
    count=np.zeros(len(frames));steps=np.zeros(len(frames))
    for r in rows:
        k=(r['step']-1)//10;count[k]+=len(r['action_ids']);steps[k]+=1
    fig,ax=plt.subplots(figsize=(12,3.5));x=np.arange(1,len(frames)+1)
    ax.stairs(count/np.maximum(steps,1),np.r_[x-.5,x[-1]+.5],baseline=None)
    ax.set(title=f'{out.parent.name} | {out.name} | actual serving count',xlabel='Upper frame',ylabel='Serving UAVs',ylim=(-.1,6.2),yticks=range(7));ax.grid(alpha=.2)
    fig.savefig(out/'serving_count.png',dpi=140,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(19,7));xy=np.asarray(payload['sensor_xy']);vmax=max(r['max_backlog'] for r in rows[:300]);im=None
    for ax,(start,end) in zip(axes,[(1,100),(101,200),(201,300)]):
        block=rows[start-1:end]
        ax.scatter(2000,2000,marker='*',s=100,c='crimson',zorder=8)
        if block:
            im=ax.scatter(*xy.T,c=block[-1]['backlog'],cmap='YlOrBr',vmin=0,vmax=vmax,s=14,zorder=4)
            for r in block:
                for ids,style in [(r['action_ids'],'-'),(r['returning_ids'],'--')]:
                    for u in ids:
                        a=r['position_before'][u];b=r['position_after'][u];ax.plot([a[0],b[0]],[a[1],b[1]],c=colors[u],ls=style,lw=.8,alpha=.8)
                        if style=='-':ax.add_patch(Circle(b,173.2,color=colors[u],alpha=.012,lw=0))
                for u in r.get('dead',[])+r.get('unsafe',[]):ax.scatter(*r['position_after'][u],marker='x',s=50,c='red',zorder=9)
            for u,pos in enumerate(block[-1]['position_after']):ax.scatter(*pos,marker='^',s=30,c=[colors[u]],edgecolors='white',zorder=7)
            title=f'Steps {start}-{min(end,len(rows))}'
        else:
            ax.scatter(*xy.T,c='gray',s=12);ax.text(.5,.5,'Episode already ended',transform=ax.transAxes,ha='center');title=f'Steps {start}-{end}: no data'
        ax.set(title=title,xlabel='East (m)',ylabel='North (m)',xlim=(0,4000),ylim=(0,4000),aspect='equal');ax.grid(alpha=.15)
    if im is not None:fig.colorbar(im,ax=list(axes),shrink=.7,label='Backlog at panel end')
    fig.legend(handles=[Line2D([0],[0],c=colors[u],label=f'U{u}') for u in range(6)],ncol=6,loc='lower center')
    fig.suptitle(f'{out.parent.name} | {out.name} | actual first300physical steps\nSolid: service; dashed: return; no padding after failure')
    fig.savefig(out/'trajectory_001_300.png',dpi=140,bbox_inches='tight');plt.close(fig)
