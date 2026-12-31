"""Paper1 power/release boundary and batch-ID priority, with real return physics."""
import numpy as np
from jv_uav.scene import Scene
from jv_uav.models import SimpleEnergyModel,LowestArrivalBatteryScheduler
from jv_uav.types import FramePlan,UAVStatus

class ChargingEnergy(SimpleEnergyModel):
    def set_chargers(self,count):
        self.charging_power_w=(float(self.cfg_single) if count==1 else float(self.cfg_multiple) if count>=2 else 0.)
    def __init__(self,cfg):
        super().__init__(cfg)
        self.cfg_single=cfg['energy']['single_charging_power_w'];self.cfg_multiple=cfg['energy']['charging_power_w']
        self.set_chargers(0)

class BoundaryScene(Scene):
    def reset(self,*,reset_rng=True):
        super().reset(reset_rng=reset_rng);self.full_pending=np.zeros(self.num_uavs,bool)
    def complete_upper_frame(self,plan,energy):
        # Reuse physical settlement exactly once, but defer boundary state changes.
        result=super().complete_upper_frame(plan,energy)
        full=result['released_ids'].copy()
        self.uav_status[result['promoted_ids']]=UAVStatus.WAITING
        self.uav_status[full]=UAVStatus.CHARGING
        self.full_pending[:]=False;self.full_pending[full]=True
        result.update(full_pending_ids=full,released_ids=np.empty(0,dtype=int),promoted_ids=np.empty(0,dtype=int))
        return result

class BoundaryScheduler(LowestArrivalBatteryScheduler):
    def __init__(self,cfg,energy):
        super().__init__(cfg,energy);self.arrival={};self.wait_queue=[]
        self.new_order=cfg['zones'].get('new_request_order','id')
        if self.new_order not in ('arrival','id'):raise ValueError('Unknown request order')
    def make_plan(self,scene,action):
        action=np.asarray(action);n=scene.num_uavs
        if action.shape!=(n,) or np.any((action!=0)&(action!=1)):raise ValueError('Expected binary requests')
        before=scene.uav_status.copy();alive=before!=UAVStatus.DEAD;requested=alive&(action==1)
        trip=self.energy_model.return_trip(scene.uav_pos,scene.airship_pos)
        inzone=np.isin(before,[UAVStatus.WAITING,UAVStatus.CHARGING])
        assigned=before.copy()
        released=np.flatnonzero((before==UAVStatus.CHARGING)&(scene.full_pending|~requested))
        assigned[released]=UAVStatus.SERVING;scene.full_pending[released]=False
        assigned[(before==UAVStatus.WAITING)&~requested]=UAVStatus.SERVING
        # Actor has already observed the previous frame's full chargers/waiters.
        # Existing waiting requests fill vacated docks BEFORE new serving requests.
        queue=[u for u in self.wait_queue if assigned[u]==UAVStatus.WAITING]
        queue += [int(u) for u in np.flatnonzero(assigned==UAVStatus.WAITING) if u not in queue]
        free=self.charging_slots-int(np.sum(assigned==UAVStatus.CHARGING));promoted=queue[:free];queue=queue[free:]
        assigned[promoted]=UAVStatus.CHARGING
        new=np.flatnonzero((assigned==UAVStatus.SERVING)&requested)
        for u in new:self.arrival[int(u)]=scene.now_sec+(0 if inzone[u] else float(trip.time_sec[u]))
        if self.new_order=='arrival':new=sorted(map(int,new),key=lambda u:(self.arrival[u],u))
        free=self.charging_slots-int(np.sum(assigned==UAVStatus.CHARGING))
        for u in new:
            if free>0:assigned[u]=UAVStatus.CHARGING;free-=1
            elif len(queue)<self.waiting_slots:assigned[u]=UAVStatus.WAITING;queue.append(int(u))
        self.wait_queue=queue
        accepted=np.isin(assigned,[UAVStatus.CHARGING,UAVStatus.WAITING])
        for u in list(self.arrival):
            if not accepted[u]:self.arrival.pop(u)
        distance=np.where(accepted&~inzone,trip.distance_m,0)
        time=np.where(accepted&~inzone,trip.time_sec,0)
        energy=np.where(accepted&~inzone,trip.energy_frac,0)
        failed=accepted&((scene.uav_battery-energy<0)|(time>self.frame_sec))
        self.energy_model.set_chargers(int(np.sum((assigned==UAVStatus.CHARGING)&~failed)))
        self.last_released=released;self.last_promoted=np.array(promoted,int)
        return FramePlan(requested,assigned,before,scene.uav_pos.copy(),scene.uav_battery.copy(),
            distance,time,energy,(scene.uav_battery-energy).astype(np.float32),
            np.where(assigned==UAVStatus.CHARGING,np.maximum(0,self.frame_sec-time),0),
            np.where(assigned==UAVStatus.WAITING,np.maximum(0,self.frame_sec-time),0),failed)
