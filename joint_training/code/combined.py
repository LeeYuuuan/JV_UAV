"""Join reviewed frame physics to the exact V10 set-based lower interface."""
from pathlib import Path
import sys,copy
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'vendor'))
from jv_uav.scene import Scene
from jv_uav.models import LowestArrivalBatteryScheduler,SimpleEnergyModel
from jv_uav.types import FramePlan,UAVStatus
from jv_uav.metrics import EpisodeMetrics
from jv_uav.low_env import LowEnv
from jv_uav.low_runner import LowFrameRunner
from jv_uav.upper_env import UpperEnv
from lower_reference import Environment as LowerReference,Status

class FIFOScheduler(LowestArrivalBatteryScheduler):
    """Retain dock holders; vacant dock/wait positions follow physical arrival FIFO."""
    def __init__(self,cfg,energy):
        super().__init__(cfg,energy);self.arrival={}
    def make_plan(self,scene,action):
        action=np.asarray(action);n=scene.num_uavs
        if action.shape!=(n,) or np.any((action!=0)&(action!=1)):raise ValueError('Expected six binary charging requests')
        alive=scene.uav_status!=UAVStatus.DEAD;requested=alive&(action==1)
        trip=self.energy_model.return_trip(scene.uav_pos,scene.airship_pos)
        inzone=np.isin(scene.uav_status,[UAVStatus.WAITING,UAVStatus.CHARGING])
        for u in range(n):
            if not requested[u]:self.arrival.pop(u,None)
            elif u not in self.arrival:self.arrival[u]=scene.now_sec+(0 if inzone[u] else float(trip.time_sec[u]))
        order=lambda ids:sorted(map(int,ids),key=lambda u:(self.arrival[u],u))
        charging=list(np.flatnonzero(requested&(scene.uav_status==UAVStatus.CHARGING)))
        remaining=order([u for u in np.flatnonzero(requested) if u not in charging])
        take=min(self.charging_slots-len(charging),len(remaining));charging+=remaining[:take];remaining=remaining[take:]
        waiting=remaining[:self.waiting_slots]
        assigned=np.full(n,int(UAVStatus.SERVING),np.int8);assigned[~alive]=UAVStatus.DEAD;assigned[charging]=UAVStatus.CHARGING;assigned[waiting]=UAVStatus.WAITING
        accepted=np.isin(assigned,[UAVStatus.CHARGING,UAVStatus.WAITING]);distance=np.where(accepted&~inzone,trip.distance_m,0);time=np.where(accepted&~inzone,trip.time_sec,0);energy=np.where(accepted&~inzone,trip.energy_frac,0)
        for u in list(self.arrival):
            if not accepted[u]:self.arrival.pop(u)
        return FramePlan(requested,assigned,scene.uav_status.copy(),scene.uav_pos.copy(),scene.uav_battery.copy(),distance,time,energy,(scene.uav_battery-energy).astype(np.float32),np.where(assigned==UAVStatus.CHARGING,np.maximum(0,self.frame_sec-time),0),np.where(assigned==UAVStatus.WAITING,np.maximum(0,self.frame_sec-time),0),accepted&((scene.uav_battery-energy<0)|(time>self.frame_sec)))

class FIFOScene(Scene):
    def complete_upper_frame(self,plan,energy):
        result=super().complete_upper_frame(plan,energy)
        for uid in result['released_ids']:self.scheduler.arrival.pop(int(uid),None)
        # Preserve the reviewed frame-end release timing, replacing only promotion order.
        self.uav_status[result['promoted_ids']]=UAVStatus.WAITING
        waiting=self.waiting_ids();vacancy=int(self.cfg['zones']['charging_slots'])-len(self.charging_ids())
        selected=sorted(map(int,waiting),key=lambda u:(self.scheduler.arrival.get(u,self.now_sec),u))[:vacancy]
        self.uav_status[selected]=UAVStatus.CHARGING;result['promoted_ids']=np.asarray(selected,dtype=np.int64)
        return result

class LowerView(LowerReference):
    """Read-only V10 observation adapter; Scene remains the physical source of truth."""
    def __init__(self,scene,cfg,energy):
        self.scene=scene;self.cfg=cfg;self.world=scene.cfg;self.energy=energy;self.energy_enabled=True
        self.sensor_xy=scene.sensor_pos;self.n=scene.num_uavs;self.m=scene.num_sensors;self.size=scene.world_size;self.home=scene.airship_pos;self.max_distance=scene.max_move_distance_m;self.radius=float(scene.cfg['uavs']['coverage_radius_m']);self.plan=None
    def observation(self):
        s=self.scene;self.xy=s.uav_pos.copy();self.soc=s.uav_battery.copy();self.age=s.sensor_last_visit_sec.copy();self.backlog=s.sensor_backlog.copy();self.step_count=s.low_step_total
        mapping={0:int(Status.SERVING),1:int(Status.WAITING),2:int(Status.CHARGING),3:int(Status.STOPPED)};self.status=np.array([mapping[int(x)] for x in s.uav_status],np.int8)
        p=self.plan
        if p is not None and s.upper_step==getattr(self,'plan_upper_step',s.upper_step):
            elapsed=s.step_in_frame*s.low_step_sec;cap=self.energy.capacity_wh*3600
            for u in np.flatnonzero(np.isin(p.assigned_status,[UAVStatus.WAITING,UAVStatus.CHARGING])):
                if p.frame_start_status[u] in (UAVStatus.WAITING,UAVStatus.CHARGING):continue
                duration=float(p.return_time_sec[u]);climb=self.energy.height_m/self.energy.climb_speed_mps
                available=float(p.frame_start_battery[u])*cap
                flight_limit=available/self.energy.climb_power_w if available<climb*self.energy.climb_power_w else climb+(available-climb*self.energy.climb_power_w)/self.energy.horizontal_power_w
                flight_elapsed=min(elapsed,flight_limit)
                used=self.energy.climb_power_w*min(flight_elapsed,climb)+self.energy.horizontal_power_w*max(0,min(flight_elapsed,duration)-climb)
                self.soc[u]=max(0,float(p.frame_start_battery[u])-used/cap)
                fraction=min(1,max(0,flight_elapsed-climb)/max(duration-climb,1e-8));self.xy[u]=p.frame_start_pos[u]+fraction*(self.home-p.frame_start_pos[u])
                if elapsed<duration:self.status[u]=Status.STOPPED if flight_limit<duration and elapsed>=flight_limit else Status.RETURNING
                elif p.assigned_status[u]==UAVStatus.CHARGING:self.soc[u]=min(1,self.soc[u]+(elapsed-duration)*self.energy.charging_power_w/cap)
            # In-zone chargers also evolve in context; actual settlement occurs once at frame end.
            for u in np.flatnonzero((p.assigned_status==UAVStatus.CHARGING)&np.isin(p.frame_start_status,[UAVStatus.CHARGING,UAVStatus.WAITING])):
                self.soc[u]=min(1,float(p.frame_start_battery[u])+elapsed*self.energy.charging_power_w/cap)
        return super().observation()

class MergedLowEnv(LowEnv):
    def __init__(self,scene,energy,metrics,world,lower):
        super().__init__(scene,energy,metrics,world);self.view=LowerView(scene,lower,energy);self.lower=lower;self.owner=None
    def observation(self):return self.view.observation()
    def lower_weight(self,uid):
        assessor=self.owner.failure_assessor;r=assessor.references.get(int(uid))
        if not r:return 0.
        soc=r['frame_start_soc'];tol=assessor.tolerance
        if soc+tol<r['optimistic_required_soc']:return 0.
        if soc+tol>=r['reference_required_soc']:return 1.
        return 1-assessor.shared
    def step(self,action):
        obs=self.observation();result=super().step(action);rw=self.lower['reward'];v=np.asarray(result.collected_per_sensor,dtype=np.float64);mx=float(v.max(initial=0));pn=mx*float(np.sum((v/mx)**rw['pnorm_p'])**(1/rw['pnorm_p'])) if mx else 0.
        required=self.energy_model.return_trip(result.position_after,self.scene.airship_pos).energy_frac+self.scene.return_reserve_frac
        alive=np.setdiff1d(result.serving_ids,result.dead_during_step);deficit=np.maximum(required-self.scene.uav_battery,0);weighted=sum(float(deficit[u])*self.lower_weight(u) for u in alive)
        result.reward_terms=dict(task=-result.system_max_post_service/rw['backlog_reference_packets'],collection=rw['collection_weight']*pn/rw['backlog_reference_packets'],boundary=-rw['boundary_per_uav']*int(result.oob_mask.sum()),energy_deficit=-rw['energy_deficit_weight']*weighted/rw['energy_deficit_scale_soc'],return_failure=0.,shaping=0.)
        result.reward=float(sum(result.reward_terms.values()));result.joint_obs=obs;result.joint_required=required;result.joint_deficit=deficit;return result
    def apply_final_return_penalty(self,result,unsafe_serving_ids,*,lower_failure_weights=None):
        result.return_unsafe_ids=unsafe_serving_ids.copy();rw=self.lower['reward'];weights=np.ones(len(unsafe_serving_ids)) if lower_failure_weights is None else lower_failure_weights
        d=np.linalg.norm(result.position_after[unsafe_serving_ids]-self.scene.airship_pos,axis=1)
        result.reward_terms['return_failure']=-float(np.sum(weights*(rw['return_failure_per_uav']+rw['return_distance_weight']*d/rw['return_distance_scale_m'])));result.reward=float(sum(result.reward_terms.values()))

class JointEnvironment(UpperEnv):
    def __init__(self,world,lower):
        scene=FIFOScene(world);energy=SimpleEnergyModel(world);metrics=EpisodeMetrics(world,scene.sensor_pos);low=MergedLowEnv(scene,energy,metrics,world,lower);runner=LowFrameRunner(low,lambda obs:np.zeros((len(obs['ids']),2),np.float32),energy);scheduler=FIFOScheduler(world,energy);scene.scheduler=scheduler
        super().__init__(world,scene,scheduler,energy,runner,metrics);low.owner=self;self.lower=lower;self.rows=[]
    def reset(self,*,reset_rng=True):
        self.scheduler.arrival.clear();self.rows=[];self.low_runner.low_env.view.plan=None;return super().reset(reset_rng=reset_rng)
    def step(self,action):
        # UpperEnv creates exactly one physical plan, then exposes it to the lower adapter.
        original=self.scheduler.make_plan
        def planning(scene,request):
            plan=original(scene,request);self.low_runner.low_env.view.plan=plan;self.low_runner.low_env.view.plan_upper_step=scene.upper_step;return plan
        self.scheduler.make_plan=planning
        try:return super().step(action)
        finally:self.scheduler.make_plan=original;self.low_runner.low_env.view.plan=None
