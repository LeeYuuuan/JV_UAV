"""Package merged-run diagnostics; full checkpoints/replay are intentionally excluded."""
from pathlib import Path
from datetime import datetime,timezone
import sys,argparse,zipfile,json
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'code'))

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--critic',action='store_true');p.add_argument('--recent-evals',type=int,default=5);a=p.parse_args();
 if a.recent_evals<1:p.error('recent-evals must be positive')
 run=a.run.resolve();stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out=run.with_name(run.name+('_critic_' if a.critic else '_')+stamp+'.zip')
 if a.critic:
  import torch
  from learner import Trainer
  t=Trainer.load(run/'checkpoint.pt','cpu');state=dict(format='merged_critic_v1',world=t.world,cfg=t.cfg,lower=t.lower,frames=t.frames,low_steps=t.low_steps,episodes=t.episodes,upper_updates=t.upper_updates,sac_updates=t.sac_updates,pretrained=t.pretrained,phase=t.stage(),lower_phase_steps=t.lower_phase_steps,lower_actor_updates=t.lower_actor_updates,critic_warmup_updates=t.critic_warmup_updates,sac=t.sac.state_dict(),upper=t.upper.state_dict(),replay_samples=t.replay.sample(min(256,len(t.replay.items))) if t.replay.items else [])
  from io import BytesIO
  b=BytesIO();torch.save(state,b)
  with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('critic_review.pt',b.getvalue())
 else:
  files=list(run.glob('*.json'))+list(run.glob('*.jsonl'))+list(run.glob('*.png'))+list((run/'provenance').glob('*'))
  dirs=sorted(x for x in run.glob('eval_*') if x.is_dir());selected=sorted(set(dirs[:1]+dirs[-a.recent_evals:]))
  for d in selected:files.extend(x for x in d.rglob('*') if x.is_file())
  files+=sorted((run/'episode_traces').glob('*.gz'))[-3:]
  # Preparation reports identify source training progress, distinct from the new
  # run's fresh counters. Small JSON only; model/replay files remain excluded.
  extras={}
  resolved=json.loads((run/'resolved_config.json').read_text())
  for level,meta in resolved.get('pretrained',{}).items():
   raw=meta.get('path',meta.get('source_path'))
   if not raw:continue
   source=Path(raw)
   if not source.is_absolute():source=ROOT.parent/source
   for name in ['upper350_verification.json','lower_transfer_verification.json']:
    report=source.parent/name
    if report.is_file():extras[f'transfer_sources/{level}_{name}']=report.read_bytes()
  with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
   for name,data in extras.items():z.writestr(name,data)
   for f in sorted(set(files)):
    if f.suffix=='.jsonl':
     # Keep completed JSON records when packaging a running writer.
     rows=[]
     for line in f.read_bytes().splitlines(keepends=True):
      if not line.endswith(b'\n'):continue
      json.loads(line);rows.append(line)
     z.writestr(f.relative_to(run).as_posix(),b''.join(rows))
    else:z.write(f,f.relative_to(run))
 print(out)
if __name__=='__main__':main()
