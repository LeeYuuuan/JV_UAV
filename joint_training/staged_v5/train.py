"""Isolated v5: upper collection plus overdue renewal; unchanged staged training."""
from pathlib import Path
import sys,argparse,time,copy,random,gzip,json,hashlib,zipfile,signal,tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
import numpy as np
import torch,yaml
from learner import Trainer,write,append
from figures import curves,evaluation

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto');p.add_argument('--frames',type=int,default=None,help='Optional additional-frame cap; default runs both configured phases');p.add_argument('--upper-updates',type=int);p.add_argument('--lower-steps',type=int);p.add_argument('--add-lower-steps',type=int,default=0);p.add_argument('--output',type=Path,default=ROOT/'runs/overdue_tau2400_seed43');p.add_argument('--resume',type=Path);p.add_argument('--upper-pretrained',type=Path);p.add_argument('--lower-pretrained',type=Path);p.add_argument('--config',type=Path,default=ROOT/'configs/joint.yaml');p.add_argument('--prepare-pretrained',action='store_true');p.add_argument('--upper-source-run',type=Path,default=Path.home()/'Code/P1_J/runs/fixed_g095_l095_seed46_entropy0.01_u4000');p.add_argument('--lower-source',type=Path,default=ROOT.parents[1]/'runs/reward_v10_return_fixed_v2_serial_seed43/policy_latest.pt');args=p.parse_args();torch.set_num_threads(1)
 if args.frames is not None and args.frames<=0:p.error('frames must be positive')
 device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
 if device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
 out=args.output.resolve()
 if args.prepare_pretrained:
  if args.resume or args.upper_pretrained or args.lower_pretrained:p.error('Automatic preparation requires a fresh run with no import flags')
  if out.exists() and any(out.iterdir()):p.error('Fresh output must be empty')
  from prepare_upper350 import prepare as prepare_upper
  from prepare_lower_transfer import prepare as prepare_lower
  prepared=ROOT/'pretrained'/out.name
  if not (prepared/'upper/paper1_seed46_fixed001_u4000_actor.pt').exists():prepare_upper(args.upper_source_run,prepared/'upper')
  if not (prepared/'lower/lower_v10_actor.pt').exists():prepare_lower(args.lower_source,prepared/'lower')
  args.upper_pretrained=prepared/'upper/paper1_seed46_fixed001_u4000_actor.pt';args.lower_pretrained=prepared/'lower/lower_v10_actor.pt'
 out.mkdir(parents=True,exist_ok=True)
 if args.resume and (args.upper_pretrained or args.lower_pretrained):p.error('Pretrained imports require a fresh run')
 if args.resume:
  t=Trainer.load(args.resume,device)
  # Fresh continuation output avoids ambiguous logs newer than saved replay/rollout.
  for name in ['frames.jsonl','episodes.jsonl','eval.jsonl']:
   f=out/name
   if f.exists():
    lines=f.read_text().splitlines()
    if lines:
     r=json.loads(lines[-1]);n=r.get('frames',0)
     if n>t.frames:p.error('Logs newer than checkpoint: resume to a new output directory')
 else:
  if any(out.iterdir()):p.error('Fresh output must be empty')
  cfg=yaml.safe_load(args.config.read_text());world=yaml.safe_load((ROOT/'configs/environment.yaml').read_text());lower=yaml.safe_load((ROOT/'configs/lower.yaml').read_text());world['time']['episode_upper_frames']=cfg['episode_frames'];t=Trainer(world,cfg,lower,device)
 if args.upper_updates is not None:
  if args.resume and t.stage() not in ('upper','upper_finish_episode'):p.error('Upper phase already ended; use a new experiment to retrain upper')
  t.cfg['schedule']['upper_updates']=args.upper_updates
 if args.lower_steps is not None:t.cfg['schedule']['lower_steps']=args.lower_steps
 if args.add_lower_steps<0:p.error('add-lower-steps must be nonnegative')
 t.cfg['schedule']['lower_steps']+=args.add_lower_steps
 if min(t.cfg['schedule']['upper_updates'],t.cfg['schedule']['lower_steps'])<1 or t.cfg['schedule']['critic_warmup_updates']<0:p.error('Invalid phase budgets')
 if t.stage()=='complete' and t.lower_phase_steps<t.cfg['schedule']['lower_steps']:t.change_phase('lower');t.phase_checkpoint_due=[]
 if t.stage()=='upper_finish_episode' and t.upper_updates<t.cfg['schedule']['upper_updates']:t.change_phase('upper');t.phase_checkpoint_due=[]
 if t.stage()=='upper' and t.upper_updates>=t.cfg['schedule']['upper_updates']:t.change_phase('upper_finish_episode');t.phase_checkpoint_due=[]
 imports=copy.deepcopy(t.pretrained)
 if args.upper_pretrained:
  from jv_uav.rl.transfer import read_paper1_actor,extend_collection_actor
  payload=torch.load(args.upper_pretrained,map_location='cpu',weights_only=False)
  with tempfile.TemporaryDirectory() as temporary:
   tensor_file=Path(temporary)/'actor.pt';torch.save({'actor':payload['actor']},tensor_file);state,meta=read_paper1_actor(tensor_file,6,'current_soc_return_soc',include_own_return_soc=True)
  state=extend_collection_actor(state,6)
  meta.update(local_age_columns='14 zero-initialized: all UAV local ages + self local ages',actor_input_dim=35)
  meta.update(source_path=str(args.upper_pretrained.resolve()),sha256=hashlib.sha256(args.upper_pretrained.read_bytes()).hexdigest(),source_update=payload.get('metadata',{}).get('update'));t.upper.actor.load_state_dict(state);imports['upper']=meta
 if args.lower_pretrained:
  import lower_agent
  sys.modules.setdefault('agent',lower_agent)
  d=torch.load(args.lower_pretrained,map_location='cpu',weights_only=False)
  if d['cfg']['age_scale_sec']!=t.lower['age_scale_sec'] or d['world']['world']['size_m']!=t.world['world']['size_m'] or d['world']['sensors']['count']!=t.world['sensors']['count']:p.error('Lower normalization/sensor input mismatch')
  if d['cfg']['target_mode']!=t.lower['target_mode'] or d['cfg']['target_count']!=t.lower['target_count']:p.error('Lower target input mismatch')
  t.sac.actor.load_state_dict(d['sac']['actor'],strict=True);imports['lower']=dict(path=str(args.lower_pretrained),sha256=hashlib.sha256(args.lower_pretrained.read_bytes()).hexdigest(),source_steps=d.get('steps'),source_sha256=d.get('source_sha256'),imported='actor only; critics/optimizers/replay fresh')
 t.pretrained=imports
 write(out/'resolved_config.json',dict(version=t.cfg['version'],world=t.world,joint=t.cfg,lower=t.lower,pretrained=imports,upper_actor_features=35,upper_critic_features=50))
 calibration=ROOT/'TAU_SELECTION.json'
 if calibration.is_file():write(out/'overdue_calibration.json',json.loads(calibration.read_text(encoding='utf-8')))
 print(f"Upper overdue renewal | tau={t.world['reward']['upper_overdue_tau_sec']:.0f}s | per-sensor slope={t.world['reward']['upper_overdue_per_sensor']} | score cap={t.world['reward']['upper_overdue_sensor_score_cap']} | frame cap={t.world['reward']['upper_overdue_frame_cap']} (final reward units, no /10)",flush=True)
 print(f"Schedule | upper PPO updates={t.cfg['schedule']['upper_updates']} | lower physical steps={t.cfg['schedule']['lower_steps']} | lower frozen during upper phase",flush=True)
 provenance=out/'provenance';provenance.mkdir(exist_ok=True);stamp=str(time.time_ns());sources=[f for folder in ['code','configs'] for f in (ROOT/folder).rglob('*') if f.is_file() and f.suffix in ['.py','.yaml']]+[Path(__file__),ROOT/'redraw_upper_eval.py']
 with zipfile.ZipFile(provenance/f'source_{stamp}.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in sources:z.write(f,f.relative_to(ROOT))
 write(provenance/f'manifest_{stamp}.json',dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},start_frames=t.frames,start_low_steps=t.low_steps,sources={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}))
 end=t.frames+args.frames if args.frames is not None else None;start=t.frames;started=time.perf_counter();best_key=None;bestfile=out/'best_eval.json';stop_requested=[False]
 def stop(signum,frame):stop_requested[0]=True
 signal.signal(signal.SIGINT,stop)
 if hasattr(signal,'SIGTERM'):signal.signal(signal.SIGTERM,stop)
 if bestfile.exists():best_key=tuple(json.loads(bestfile.read_text())['selection_key'])
 def evaluate(full):
  nonlocal best_key
  totals=[];summaries=[]
  # Deterministic queries and environment constructors must not perturb training RNG.
  py=random.getstate();npstate=np.random.get_state();rng=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all() if device=='cuda' else None
  try:
   for seed in ([1001,1002,1003] if full else [1001]):
    summary,payload=t.evaluate(seed);t.evals.append(summary);append(out/'eval.jsonl',summary);
    for lowrow in payload['rows']:
     for key,kind in [('dead','actual_depletion'),('unsafe','unable_to_return')]:
      for uid in lowrow[key]:append(out/'eval_safety_events.jsonl',dict(type=kind,seed=seed,training_episode=t.episodes,training_frames=t.frames,episode_step=lowrow['step'],uav=uid,position=lowrow['position_after'][uid]))
    totals.append(summary['mean_max_backlog']);summaries.append(summary);print(f"eval seed={seed} frames={summary['eval_frames']} S={summary['serving_mean']:.2f} overdue={summary['upper_reward_statistics']['overdue_renewal']['mean']:.3f} bonus_active={summary['upper_reward_statistics']['overdue_renewal']['nonzero_fraction']:.1%} windows20={summary['service_runs_ge20']} Bmax={summary['mean_max_backlog']:.1f} dead={summary['dead_count']} unsafe={summary['unsafe_count']}",flush=True)
    if full:
     folder=out/f'eval_{t.frames:08d}'/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);write(folder/'summary.json',summary)
     with gzip.open(folder/'trace.json.gz','wt') as f:json.dump(payload,f,separators=(',',':'))
     evaluation(payload,folder,t.env.scene.airship_pos,float(t.world['uavs']['coverage_radius_m']),float(t.world['sensors']['partition_radius_m']))
   score=float(np.mean(totals))
   policy=dict(version=t.cfg['version'],frames=t.frames,cfg=t.cfg,lower=t.lower,world=t.world,upper_actor=t.upper.actor.state_dict(),lower_actor=t.sac.actor.state_dict())
   torch.save(policy,out/'policy_latest.pt')
   key=(sum(r['failed_uav_count'] for r in summaries),-sum(r['eval_frames'] for r in summaries),score)
   if full and (best_key is None or key<best_key):
    best_key=key;torch.save(policy,out/'policy_best.pt');write(bestfile,dict(frames=t.frames,mean_max_backlog=score,selection_key=list(key),selection='lexicographic fewer deaths, more survived frames, lower mean max backlog'))
  finally:
   random.setstate(py);np.random.set_state(npstate);torch.set_rng_state(rng)
   if cuda is not None:torch.cuda.set_rng_state_all(cuda)
 def save():t.timed('checkpoint_save',t.save,out/'checkpoint.pt')
 last_eval=-1;last_full_eval=-1
 try:
  if t.frames==0:evaluate(True);last_eval=t.frames;last_full_eval=t.frames
  while t.stage()!='complete' and (end is None or t.frames<end) and not stop_requested[0]:
   row=t.timed('frame_inclusive',t.frame,out)
   if t.frames%50==0 or row['terminated'] or t.frames%t.cfg['upper_rollout_steps']==0:print(f"frames={t.frames:08d} low_steps={t.low_steps:08d} ep={t.episodes} PPO={t.upper_updates} SAC={t.sac_updates} stage={t.stage()} S={row['serving_count']} requests={row['request_count']} elapsed={(time.perf_counter()-started)/60:.1f}m",flush=True)
   if row['phase']=='upper' and (t.frames%t.cfg['upper_rollout_steps']==0 or row['terminated']):
    from upper_overdue import reward_statistics
    stats=t.last_upper_reward_statistics if t.frames%t.cfg['upper_rollout_steps']==0 and t.last_upper_reward_statistics else reward_statistics(t.episode_upper_frames)
    print('  upper reward/frame | '+' | '.join(f"{k}={v['mean']:+.3f}" for k,v in stats.items() if k!='overdue_activity'),flush=True)
   if t.frames%t.cfg['eval_every_frames']==0:
    full=t.frames%t.cfg['full_eval_every_frames']==0;evaluate(full);last_eval=t.frames
    if full:last_full_eval=t.frames
   if t.frames%t.cfg['plot_every_frames']==0:t.timed('plotting',curves,t,out)
   if t.frames%t.cfg['checkpoint_every_frames']==0:save()
   if t.phase_checkpoint_due:
    stages=t.phase_checkpoint_due[:];t.phase_checkpoint_due=[]
    
    for stage in dict.fromkeys(stages):t.save(out/f'checkpoint_stage_{stage}.pt')
    save()
    if t.frames!=last_full_eval:evaluate(True);last_eval=t.frames;last_full_eval=t.frames
   if t.frames%50==0:write(out/'live_status.json',dict(frames=t.frames,low_steps=t.low_steps,episodes=t.episodes,upper_updates=t.upper_updates,sac_updates=t.sac_updates,phase=t.stage(),last_losses=t.last_loss,additional_target_frames=args.frames,schedule=t.cfg['schedule'],lower_phase_steps=t.lower_phase_steps,lower_actor_updates=t.lower_actor_updates,critic_warmup_updates=t.critic_warmup_updates))
 except KeyboardInterrupt:print('Interrupted; saving at completed frame boundary.',flush=True)
 # No environment mutations occur during plotting/evaluation/checkpointing.
 if t.frames!=last_full_eval and not stop_requested[0]:evaluate(True)
 save();t.timed('plotting',curves,t,out)
 write(out/'live_status.json',dict(frames=t.frames,low_steps=t.low_steps,episodes=t.episodes,upper_updates=t.upper_updates,sac_updates=t.sac_updates,phase=t.stage(),schedule=t.cfg['schedule'],lower_phase_steps=t.lower_phase_steps,lower_actor_updates=t.lower_actor_updates,critic_warmup_updates=t.critic_warmup_updates,stopped=True))
 write(out/'timing_summary.json',dict(start_frames=start,frames=t.frames,new_frames=t.frames-start,wall_seconds=time.perf_counter()-started,stages=t.timing,stage_scope='frame_inclusive contains lower actions and learner updates; do not sum it with nested stages',completed_budget=t.stage()=='complete',phase=t.stage(),upper_updates=t.upper_updates,lower_phase_steps=t.lower_phase_steps,lower_actor_updates=t.lower_actor_updates))
 print(f'Saved {out}/checkpoint.pt | phase={t.stage()} additional_frames={t.frames-start} upper_updates={t.upper_updates} lower_phase_steps={t.lower_phase_steps}',flush=True)
if __name__=='__main__':main()
