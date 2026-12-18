"""Validate the selected server Paper1 run and export an actor-only warm start."""
from pathlib import Path
import argparse, hashlib, json, sys, tempfile
import torch
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'code/vendor'))
from jv_uav.rl.transfer import Paper1Actor, read_paper1_actor

RUN_NAME = 'fixed_g095_l095_seed46_entropy0.01_u4000'

def prepare(run, output):
    cfg = json.loads((run/'resolved_config.json').read_text())
    expected = dict(gamma=.95, gae_lambda=.95, entropy_coef=.01,
                    rollout_len=1024, ppo_epochs=4, minibatch_size=128,
                    actor_hidden_dim=512, actor_lr=.0001, critic_lr=.0001)
    for key, value in expected.items():
        if cfg['training'].get(key) != value: raise ValueError(f'Source config mismatch: {key}')
    for key, value in dict(n_uav=6, cw_reward=0., dead_penalty=10., reward_divisor=10).items():
        if cfg['env'].get(key) != value: raise ValueError(f'Source environment mismatch: {key}')
    if cfg.get('seed') != 46: raise ValueError('Expected source seed46')
    checkpoint = run/'checkpoints/mappo_n6_decay4000.pt'
    data = torch.load(checkpoint, map_location='cpu', weights_only=False)
    meta = data['metadata']
    if (meta['n_uav'], meta['actor_obs_dim'], meta['update']) != (6,14,4000):
        raise ValueError('Expected independent6-UAV14-feature update4000 checkpoint')
    for key in expected:
        if key in data['cfg'] and data['cfg'][key] != expected[key]:
            raise ValueError(f'Checkpoint configuration mismatch: {key}')
    evaluations = [json.loads(l) for l in (run/'eval_diagnostics.jsonl').read_text().splitlines() if l.strip()]
    tail = [r for r in evaluations if 3901 <= r['update'] <= 4000]
    if len(tail) != 300 or any(r['steps'] != 100 or r['death'] or r['serving_total'] < 350 for r in tail):
        raise ValueError('Latest100 updates do not match the archived stable350+ evaluation plateau')
    if sorted((r['update'],r['trial']) for r in tail) != [(u,t) for u in range(3901,4001) for t in range(3)]:
        raise ValueError('Missing or duplicated evaluation trials')
    source = Paper1Actor(6,512);source.load_state_dict(data['actor'], strict=True)
    with tempfile.TemporaryDirectory() as temp:
        small = Path(temp)/'actor.pt';torch.save({'actor':data['actor']},small)
        state, mapping = read_paper1_actor(small,6,'current_soc_return_soc',include_own_return_soc=True)
    target = Paper1Actor(6,512,True,True);target.load_state_dict(state,strict=True)
    # Test the actual selected tensors on valid per-UAV identities and randomized
    # absolute SOC/status/occupancy/return costs. New7columns must remain exactly0.
    gen = torch.Generator().manual_seed(1234)
    soc = torch.rand(128,6,generator=gen)
    identity = torch.eye(6).expand(128,-1,-1)
    status = torch.nn.functional.one_hot(torch.randint(4,(128,6),generator=gen),4).float()
    occupancy = torch.randint(3,(128,2),generator=gen).float()/2
    raw = torch.cat([soc[:,None,:].expand(-1,6,-1),identity,status,occupancy[:,None,:].expand(-1,6,-1),torch.rand(128,6,6,generator=gen)],-1)
    with torch.no_grad():
        old_features = target.old_features(raw)[...,:14]
        a = source.logits(source.net(old_features));b = target.categorical_logits(raw)
        error = float((a-b).abs().max())
        probability_error = float((a.softmax(-1)-b.softmax(-1)).abs().max())
    if not torch.allclose(a,b,atol=1e-5,rtol=1e-5) or probability_error > 1e-5:
        raise ValueError('Actual selected actor failed transfer parity')
    report = dict(source_run=str(run.resolve()), source_checkpoint=str(checkpoint.resolve()),
                  source_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  metadata=meta, source_training=cfg['training'],
                  last100updates=dict(evaluations=len(tail),min_serving=min(r['serving_total'] for r in tail),
                      max_serving=max(r['serving_total'] for r in tail),mean_serving=sum(r['serving_total'] for r in tail)/len(tail),deaths=0),
                  transfer_logit_max_error=error,transfer_probability_max_error=probability_error,
                  input='old14 absolute-SOC features retained;7 new return-SOC columns zero',
                  imported='upper actor only; upper critic and lower SAC fresh')
    output.mkdir(parents=True,exist_ok=True)
    artifact = output/'paper1_seed46_fixed001_u4000_actor.pt'
    if artifact.exists():
        old = torch.load(artifact,map_location='cpu',weights_only=False)
        if old.get('source_sha256') != report['source_sha256']: raise ValueError('Output already contains a different source')
    torch.save(dict(actor=data['actor'],metadata=meta,source_sha256=report['source_sha256']),artifact)
    (output/'upper350_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));print(f'Validated actor saved: {artifact}')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,default=Path.home()/'Code/P1_J/runs'/RUN_NAME)
    parser.add_argument('--output',type=Path,default=ROOT/'pretrained/upper350_seed46')
    args=parser.parse_args();torch.set_num_threads(1);prepare(args.source_run,args.output)
