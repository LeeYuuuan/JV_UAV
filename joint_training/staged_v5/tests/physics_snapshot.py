"""One deterministic frame for old/new physics parity in separate processes."""
from pathlib import Path
import json, sys
import numpy as np
import yaml

root=Path(sys.argv[1]);sys.path[:0]=[str(root/'code'),str(root/'code/vendor')]
from combined import JointEnvironment

w=yaml.safe_load((root/'configs/environment.yaml').read_text())
l=yaml.safe_load((root/'configs/lower.yaml').read_text())
e=JointEnvironment(w,l);e.reset()
e.scene.sensor_pos[:]=e.scene.airship_pos
e.scene.sensor_last_visit_sec[:]=4740
ob,r,t,tr,info=e.step(np.zeros(6,int))
payload=dict(soc=e.scene.uav_battery.tolist(),xy=e.scene.uav_pos.tolist(),
    ages=e.scene.sensor_last_visit_sec.tolist(),backlog=e.scene.sensor_backlog.tolist(),
    roles=e.scene.uav_status.tolist(),wait_queue=e.scheduler.wait_queue,
    full_pending=e.scene.full_pending.tolist(),terminated=t,truncated=tr,
    upper_terms=info['reward_terms'],steps=[dict(
        energy=s.energy_used_frac.tolist(),xy=s.position_after.tolist(),
        collected=s.collected_per_sensor.tolist(),owner=s.sensor_owner.tolist(),
        reward=s.reward,terms=s.reward_terms,arrivals=s.arrivals.tolist())
        for s in info['low_frame'].steps])
Path(sys.argv[2]).write_text(json.dumps(payload,sort_keys=True))
