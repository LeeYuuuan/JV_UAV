"""Package merged-run diagnostics; full checkpoints/replay are intentionally excluded."""
from pathlib import Path
from datetime import datetime,timezone
import sys,argparse,zipfile,json
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'code'))

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--critic',action='store_true');a=p.parse_args();run=a.run.resolve();stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out=run.with_name(run.name+('_critic_' if a.critic else '_')+stamp+'.zip')
 if a.critic:
  import torch
  from learner import Trainer
  t=Trainer.load(run/'checkpoint.pt','cpu');state=dict(format='merged_critic_v1',world=t.world,cfg=t.cfg,lower=t.lower,frames=t.frames,low_steps=t.low_steps,sac=t.sac.state_dict(),upper=t.upper.state_dict(),replay_samples=t.replay.sample(min(256,len(t.replay.items))) if t.replay.items else [])
  from io import BytesIO
  b=BytesIO();torch.save(state,b)
  with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('critic_review.pt',b.getvalue())
 else:
  files=list(run.glob('*.json'))+list(run.glob('*.jsonl'))+list(run.glob('*.png'))+list((run/'provenance').glob('*'))
  dirs=sorted(x for x in run.glob('eval_*') if x.is_dir());selected=sorted(set(dirs[:1]+dirs[-3:]))
  for d in selected:files.extend(x for x in d.rglob('*') if x.is_file())
  files+=sorted((run/'episode_traces').glob('*.gz'))[-3:]
  with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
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
