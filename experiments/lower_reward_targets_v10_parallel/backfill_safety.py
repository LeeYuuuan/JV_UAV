"""Reconstruct safety events from saved traces; write separate backfill outputs."""
from pathlib import Path
import argparse,gzip,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from environment import Environment
from safety_diagnostics import events_for_row,summarize_safety,VERSION
from safety_plots import training_safety,evaluation_safety

def read_lines(path):
    result=[]
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:result.append(json.loads(line))
            except ValueError:continue
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--plot-recent-evals',type=int,default=1);a=p.parse_args()
    if a.plot_recent_evals<0:p.error('plot count must be nonnegative')
    run=a.run.resolve();resolved=json.loads((run/'resolved_config.json').read_text(encoding='utf-8'));world=resolved['environment'];cfg=resolved['training']
    output=run/'safety_backfill';output.mkdir(exist_ok=True)
    history=read_lines(run/'episodes.jsonl');evals=read_lines(run/'eval.jsonl');episodes={r['episode']:r for r in history};ev_index={(r['training_steps'],r['seed']):r for r in evals}
    dt=float(world['time']['low_step_sec']);period=cfg['check_every'];skipped=[];train_count=eval_count=0
    eval_dirs=sorted(f for f in run.glob('eval_*') if f.is_dir());plot_dirs=set(eval_dirs[-a.plot_recent_evals:]) if a.plot_recent_evals else set()
    with (output/'train_safety_events.jsonl').open('w',encoding='utf-8') as tr,(output/'eval_safety_events.jsonl').open('w',encoding='utf-8') as ev:
        files=list(run.glob('episode_traces/episode_*.json.gz'))+list(run.glob('eval_*/seed_*/trace.json.gz'))
        for path in sorted(files):
            try:
                with gzip.open(path,'rt',encoding='utf-8') as f:data=json.load(f)
            except (OSError,EOFError,ValueError):skipped.append(str(path));continue
            rows=data if isinstance(data,list) else data['rows'];summary=summarize_safety(rows,dt,period)
            if path.parent.name=='episode_traces':
                episode=int(path.name.split('_')[1].split('.')[0]);end=episodes.get(episode,{}).get('training_steps',episode*cfg['episode_steps']);train_count+=1
                if episode in episodes:episodes[episode].update(summary)
                for row in rows:
                    for event in events_for_row(row,dt,period):tr.write(json.dumps(dict(event,episode=episode,worker_id=row.get('worker_id'),training_steps=row.get('training_steps',end-len(rows)+row['step']),phase='train',source='saved_trace_backfill'))+'\n')
            else:
                step=int(path.parents[1].name[5:]);seed=int(path.parent.name[5:]);eval_count+=1
                if (step,seed) in ev_index:ev_index[(step,seed)].update(summary)
                for row in rows:
                    for event in events_for_row(row,dt,period):ev.write(json.dumps(dict(event,training_steps=step,seed=seed,phase='eval',source='saved_trace_backfill'))+'\n')
                if path.parents[1] in plot_dirs:
                    import numpy as np
                    env=Environment(world,cfg,seed);env.sensor_xy=np.asarray(data['sensor_xy'],dtype=np.float32);env.rows=rows
                    dest=output/path.parents[1].name/path.parent.name;dest.mkdir(parents=True,exist_ok=True);evaluation_safety(env,dest)
    training_safety(history,evals,output)
    result=dict(diagnostics_version=VERSION,training_episodes_with_saved_traces=train_count,total_training_episodes=len(history),eval_traces_recovered=eval_count,total_logged_evals=len(evals),incomplete_or_invalid_traces=skipped,
                original_logs_untouched=True,warning='Missing legacy episodes remain gaps; unrecorded positions cannot be reconstructed.')
    (output/'backfill_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print(output)
if __name__=='__main__':main()
