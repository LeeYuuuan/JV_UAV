"""Snapshot and validate the running standalone V10 policy for joint actor transfer."""
from pathlib import Path
import argparse, hashlib, json, sys
import torch, yaml
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
sys.path.insert(0,str(ROOT/'code/vendor'))
import lower_agent
sys.modules.setdefault('agent',lower_agent)

def prepare(source, output):
    # A single open handle stays on one complete atomic policy snapshot even if
    # the standalone trainer replaces policy_latest.pt while this script reads.
    digest=hashlib.sha256()
    with source.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
        stream.seek(0);data=torch.load(stream,map_location='cpu',weights_only=False)
    cfg=data['cfg'];world=data['world']
    lower=yaml.safe_load((ROOT/'configs/lower.yaml').read_text())
    target_world=yaml.safe_load((ROOT/'configs/environment.yaml').read_text())
    for key in ['target_mode','target_count','age_scale_sec','energy_mode','check_every']:
        if cfg.get(key)!=lower.get(key): raise ValueError(f'Lower input mismatch: {key}')
    for key in ['hidden','heads','gamma']:
        if cfg['sac'][key]!=lower['sac'][key]: raise ValueError(f'Lower network mismatch: {key}')
    if cfg.get('experiment_tag')!='v10_shared_return_fixed_v2': raise ValueError('Expected fixed-return-v2 source')
    for key in ['return_failure_per_uav','return_distance_weight']:
        if cfg['reward'][key]!=lower['reward'][key]: raise ValueError(f'Wrong lower reward version: {key}')
    for key in ['size_m','airship_xy_m']:
        if world['world'][key]!=target_world['world'][key]: raise ValueError(f'Lower coordinate mismatch: {key}')
    if world['sensors']!=target_world['sensors'] or world['seeds']['map_seed']!=target_world['seeds']['map_seed']:
        raise ValueError('Sensor map/order differs from joint input')
    actor=lower_agent.Actor(target_world['sensors']['count'],lower['sac']['hidden'],lower['sac']['heads'])
    actor.load_state_dict(data['sac']['actor'],strict=True)
    if not all(torch.isfinite(v).all() for v in actor.state_dict().values()): raise ValueError('Nonfinite actor')
    if data.get('steps',0)<978000: raise ValueError('Expected the continued trained policy, at least978000steps')
    report=dict(source=str(source.resolve()),source_sha256=digest.hexdigest(),steps=data['steps'],
                source_config=cfg,input='XY/4000,age/6000,ownSOC,ID/5,status6,shared oldest target;no backlog input',
                actor_shapes={k:list(v.shape) for k,v in actor.state_dict().items()},
                imported='lower actor only; critics/alpha/optimizers/replay fresh',
                note='Snapshot fixed at preparation time; future standalone updates are not silently imported')
    output.mkdir(parents=True,exist_ok=True)
    artifact=output/'lower_v10_actor.pt'
    # Preserve a fixed experimental source. Use a new output folder for a later policy.
    if artifact.exists():
        previous=torch.load(artifact,map_location='cpu',weights_only=False)
        if previous.get('source_sha256')!=digest.hexdigest():
            raise ValueError('A different policy was already prepared here; choose a NEW --output folder')
    torch.save(dict(cfg=cfg,world=world,sac=dict(actor=actor.state_dict()),steps=data['steps'],
                    source_sha256=digest.hexdigest(),source_path=str(source.resolve())),artifact)
    (output/'lower_transfer_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Validated lower actor at {data["steps"]} steps -> {artifact}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT.parents[1]/'runs/reward_v10_return_fixed_v2_serial_seed43/policy_latest.pt')
    p.add_argument('--output',type=Path,default=ROOT/'pretrained/dual_v1_lower')
    args=p.parse_args();torch.set_num_threads(1);prepare(args.source,args.output)
