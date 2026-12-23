"""Small read-only ZIP of recent complete eval traces for plotting."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,gzip,json,zipfile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--count',type=int,default=5)
    p.add_argument('--seed',type=int,default=1001);p.add_argument('--through',type=int)
    args=p.parse_args()
    if args.count<1:p.error('--count must be positive')
    run=args.run.resolve()
    if not run.is_dir():p.error('Run directory not found')
    candidates=[]
    for trace in run.glob(f'eval_*/seed_{args.seed}/trace.json.gz'):
        try:frame=int(trace.parent.parent.name.split('_')[-1])
        except ValueError:continue
        if frame>0 and (args.through is None or frame<=args.through):candidates.append((frame,trace))
    records=[];files={};skipped=[]
    for frame,trace in sorted(candidates,reverse=True):
        try:
            data=trace.read_bytes();decoded=json.loads(gzip.decompress(data))
            if not decoded.get('rows') or not decoded.get('frames'):raise ValueError('empty trace')
        except (OSError,EOFError,ValueError) as exc:
            skipped.append(dict(frame=frame,reason=str(exc)));continue
        files[trace.relative_to(run).as_posix()]=data
        summary=trace.with_name('summary.json')
        if summary.exists():files[summary.relative_to(run).as_posix()]=summary.read_bytes()
        records.append(dict(training_frame=frame,seed=args.seed,physical_steps=len(decoded['rows']),upper_frames=len(decoded['frames'])))
        if len(records)==args.count:break
    if not records:p.error('No completed full eval traces available')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output=run.with_name(f'{run.name}_eval_last{len(records)}_seed{args.seed}_{stamp}.zip')
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name,data in files.items():z.writestr(name,data)
        z.writestr('eval_trace_manifest.json',json.dumps(dict(run=str(run),requested=args.count,evaluations=records,skipped=skipped),indent=2))
    print(output);print(f'{len(records)}/{args.count} complete evaluations; {output.stat().st_size/1024/1024:.2f}MiB; frames {[r["training_frame"] for r in records]}')

if __name__=='__main__':main()
