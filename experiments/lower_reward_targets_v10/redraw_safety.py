"""Regenerate episode-axis and physical-step safety plots from recorded logs."""
from pathlib import Path
import argparse,json,shutil
from safety_plots import training_safety

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path);a=p.parse_args();run=a.run.resolve();out=a.output.resolve() if a.output else run/'safety_episode_v2';out.mkdir(parents=True,exist_ok=True)
 def read(name):
  path=run/name;rows=[]
  if not path.exists():return rows
  # A running writer can leave an unfinished last line. Ignore only that suffix.
  data=path.read_bytes().splitlines(keepends=True)
  for i,line in enumerate(data):
   try:rows.append(json.loads(line))
   except ValueError:
    if i!=len(data)-1 or line.endswith(b'\n'):raise
  return rows
 for name in ['resolved_config.json','train_safety_events.jsonl','eval_safety_events.jsonl']:
  src=run/name;dst=out/name
  if src.exists() and src!=dst:
   if name.endswith('.jsonl'):
    dst.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in read(name)),encoding='utf-8')
   else:shutil.copyfile(src,dst)
 training_safety(read('episodes.jsonl'),read('eval.jsonl'),out);print(out)
if __name__=='__main__':main()
