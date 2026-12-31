"""Verify zero-column upper transfer preserves charge probabilities exactly."""
from pathlib import Path
import sys,tempfile,torch,yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'));sys.path.insert(0,str(ROOT/'code/vendor'))
from jv_uav.rl.transfer import Paper1Actor,read_paper1_actor,extend_collection_actor
from jv_uav.rl.mappo import MAPPO

def main():
 torch.manual_seed(43);source=Paper1Actor(6);cfg=yaml.safe_load((ROOT/'configs/joint.yaml').read_text())['upper'];target=MAPPO(6,cfg,'cpu')
 with tempfile.TemporaryDirectory() as temp:
  p=Path(temp)/'source.pt';torch.save({'actor':source.state_dict()},p);state,meta=read_paper1_actor(p,6,'current_soc_return_soc',include_own_return_soc=True);target.actor.load_state_dict(extend_collection_actor(state,6))
  soc=torch.rand(6,6);identity=torch.eye(6);status=torch.eye(4)[torch.tensor([0,1,2,0,1,2])];occupancy=torch.rand(6,2);cost=torch.rand(6,6);raw=torch.cat([soc,identity,status,occupancy,cost,torch.rand(6,12)],1)
  oldraw=torch.cat([soc,identity,status,occupancy],1)
  with torch.no_grad():
   before=source.categorical_logits(oldraw);after=target.actor.categorical_logits(raw);error=float((before-after).abs().max());assert torch.allclose(before,after,rtol=0,atol=1e-6)
  print('Max logit error:',error)
 print('PASS:14->35features, added return-cost weights zero, matching logits within1e-6 on same currentSOC/status/occupancy/ID')
if __name__=='__main__':main()
