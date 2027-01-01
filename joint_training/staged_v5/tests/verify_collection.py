from pathlib import Path
import sys,copy,json,tempfile
import numpy as np
import torch,yaml
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code/vendor')]
from combined import JointEnvironment
from jv_uav.rl.observations import upper_observation,collection_age_features
from jv_uav.rl.mappo import MAPPO
from jv_uav.rl.transfer import Paper1Actor,read_paper1_actor,extend_collection_actor
from jv_uav.upper_env import UpperReward

def main():
    torch.set_num_threads(1)
    w=yaml.safe_load((ROOT/'configs/environment.yaml').read_text());l=yaml.safe_load((ROOT/'configs/lower.yaml').read_text());c=yaml.safe_load((ROOT/'configs/joint.yaml').read_text());checks=[]
    e=JointEnvironment(w,l);e.reset();o=upper_observation(e.scene,e.energy_model,'current_soc_return_soc');m=MAPPO(6,c['upper'],'cpu')
    assert o['actor'].shape==(6,36) and o['critic'].shape==(50,)
    assert m.actor.old_features(torch.tensor(o['actor'])).shape==(6,35)
    m.act(o);checks.append('actual actor 35 / critic 50 dimensions and distribution valid')
    e.scene.uav_pos[:]=[2000,2000];e.scene.sensor_pos[:]=[0,0];e.scene.sensor_last_visit_sec[:]=0
    e.scene.sensor_pos[0]=[2100,2000];e.scene.sensor_last_visit_sec[0]=6000
    e.scene.sensor_pos[1]=[2300,2000];e.scene.sensor_last_visit_sec[1]=12000
    v=collection_age_features(e.scene);assert np.allclose(v[:,0],np.log(2)) and np.allclose(v[:,1],np.log(3))
    before=upper_observation(e.scene,e.energy_model,'current_soc_return_soc');e.scene.sensor_backlog[:]=999999
    after=upper_observation(e.scene,e.energy_model,'current_soc_return_soc')
    assert all(np.array_equal(before[k],after[k]) for k in before)
    e.scene.sensor_last_visit_sec[1]=24000;assert collection_age_features(e.scene)[0,1]>v[0,1]
    checks.append('local / next-low-step radius ages correct; actor+critic independent of actual backlog; no age clipping plateau')
    original=Paper1Actor(6,512)
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)/'actor.pt';torch.save({'actor':original.state_dict()},p)
        state,_=read_paper1_actor(p,6,'current_soc_return_soc',include_own_return_soc=True)
        state=extend_collection_actor(state,6);m.actor.load_state_dict(state)
    for _ in range(5):
        x=torch.tensor(o['actor']);x[:,:6]=torch.rand(6,6);x[:,18:]=torch.rand(6,18)*3
        assert torch.equal(original.categorical_logits(x),m.actor.categorical_logits(x))
    checks.append('14->21->35 zero-column transfer preserves original logits exactly for arbitrary new features')
    rw=UpperReward(w)
    for b in (0,2000,5000,15000):
        reward,terms=rw(3,b,.5,lower_reward_terms=[dict(collection=.2),dict(collection=.6)])
        assert np.isclose(reward,1.5-.5-.5*b/2000+.4)
        assert 'frame_mean_system_max_post' in terms and 'frame_mean_system_max_pre' not in terms
    checks.append('reward exact formula, responsibility 0.5 counted once, backlog sensitivity beyond old cap')
    e=JointEnvironment(w,l);e.reset();_,r,_,_,info=e.step(np.zeros(6,int));low=info['low_frame']
    expected=-.5*np.mean([s.system_max_post_service for s in low.steps])/2000
    assert np.isclose(info['reward_terms']['frame_mean_system_max_post'],expected)
    assert np.isclose(info['reward_terms']['collection'],np.mean([s.reward_terms['collection'] for s in low.steps]))
    for s in low.steps:
        v=s.collected_per_sensor.astype(np.float64);mx=v.max(initial=0);pn=mx*np.sum((v/mx)**8)**(1/8) if mx else 0
        assert np.isclose(s.reward_terms['collection'],pn/2000)
    assert np.isclose(r,sum(info['reward_terms'].values()))
    checks.append('executed physical frame uses post-collection backlog and deduplicated union P8, averages actual steps')
    report=dict(passed=True,checks=checks);(ROOT/'tests/COLLECTION_REPORT.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
