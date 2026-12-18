# Selected stable upper actor transfer

Selected run: fixed_g095_l095_seed46_entropy0.01_u4000, update4000.
Uploaded archive: fixed_g095_l095_seed46_entropy0.01_u4000_20261119T020752381243Z.zip.
Archived updates3901-4000:300evals,100frames each, no deaths,serving351-352,mean351.99.
This archive contains logs/configuration but NO checkpoint tensors. The actual server
checkpoint must pass prepare_upper350.py before training. Do not substitute random
fixture weights from tests or a centralized64-action checkpoint.

The source config is gamma.95/lambda.95/fixed entropy.01,1024rollout,4epochs,
128-frame minibatches,512hidden,actor/criticLR1e-4,CW0,dead10,rewarddivisor10.
Original actor input14: ownSOC,status onehot4,Coccupancy/2,Woccupancy/2,ID/5,
all6absoluteSOC. Joint retains those exact14feature meanings and appends7returnSOC
features with zero initial first-layer weights. No RMS. Charge categoricalaction0
is correctly mapped to request1. Upper critic and lower SAC are fresh; actor finetunes.
Physics differs from the fixed-energy source, so transfer does not guarantee352joint service.

After commit/push and server pull, from ~/Code/JV_UAV (GPU2 avoids currentGPU0joint/GPU1lower runs):

```bash
python3 joint_training/prepare_upper350.py --source-run "$HOME/Code/P1_J/runs/fixed_g095_l095_seed46_entropy0.01_u4000" && CUDA_VISIBLE_DEVICES=2 python3 -u joint_training/train.py --upper-pretrained joint_training/pretrained/upper350_seed46/paper1_seed46_fixed001_u4000_actor.pt --device cuda --frames 409600 --output joint_training/runs/joint_v1_upper350_seed46_transfer_seed43
```

The preparation fails rather than launching training if the selected metadata/config,
300eval plateau, actor architecture, finite weights or actual loaded-tensor transfer
parity do not pass. It saves upper350_verification.json with source SHA256, source
configuration, plateau statistics and logit/probability error. Only actor tensors are
exported; full source checkpoint/replay is not copied. The new run records the imported
file SHA256 and keeps the source metadata inside that artifact. Source run is untouched.
--frames409600 means400PPOupdates maximum budget, not a12-hour guarantee. Do not --resume
from the fresh joint run when importing the source actor. Existing runs are unchanged.

Local preparation mechanics were tested with the real archived config/eval records and
an explicitly random test actor, including wrong-dimension rejection. The actual selected
server weights are NOT locally available; their numerical validation occurs on server.
