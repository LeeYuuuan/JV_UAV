# Merge contract

## Inputs and actions

Upper: the previously accepted21feature actor interface:
[own_currentSOC, own_status_onehot4, C/Woccupancy2, normalizedID,
 all6currentSOC, all6returnSOCcost, own_returnSOCcost]. Critic38features.
SOC remains fraction0-1, currentSOC is not reduced by return cost; return cost is
separate in SOC units, zero for UAVs already at the airship. No position and no
RunningMeanStd are added to upper inputs. Four512ReLU layers,2categorical logits;
Paper1 action0=charge maps to scheduler request1. Probability sampling is categorical,
no additive action noise. Eval uses argmax. 14feature pretrained actor can load
with7zero columns. Transfer preserves added information rather than misinterpreting
old currentSOC as an arrival margin.

Lower: original V10pack, positions/4000, age/6000seconds (no RMS/clipping change),
ID/(N-1), ownSOC, allUAVcontext/status, shared oldest target coordinates/age,
all150ages and phase(step%20)/20. No actual backlog input. Target is one global
oldest sensor, ties selected nearest any serving UAV then sensorID. Only serving
UAVs emit2Dactions; padded replay masks retain identity when serving set changes.
Actions in[-1,1] map to180m and radially clip diagonals. Sensor coverage173.2m.
Non-serving UAV context projects return position/SOC and subsequent dock charging
using actual frame-plan timing. This observation projection is not a second
physical energy deduction. All persistent settlement remains in Scene once.

## Actual environment, replacing standalone surrogates

6UAV, map4000m, airship(2000,2000),150sensors100inside/50outside r1800,
arrival.5packets/sec,60second lowstep,10lowsteps/frame,100frames/episode.
125Wh,257Wcruise,326Whover,400Wclimb,500Wcharger,6m/s,50mreturnclimb,
5m/sclimb, reserve0. Same power model for both levels; no fixed serving-energy
or lookup-backlog surrogate.2charging/2waiting places. Requests are not slots:
continuing requested chargers keep docks; FIFO vacant places by actual planned
arrival, IDtie break. A UAV requesting serve leaves even before full; rejected
charging requests serve. Waiting does not use energy. Releases/promotions happen
at frame END; a waiter promoted then does not receive earlier charging time.
Return and charging consume frame time and energy. The agreed synchronous core
settles them at frame end; this is not a new event-driven simulator.

No20-step home reset/refill. No random service masks. No unlimited charging slots.
Only the whole joint episode resets after100frames or any irrecoverable failure.
The old lower300-step episode disappears; the joint100frame horizon is at most1000steps.
This necessarily changes state visitation and return-check cadence: check at each
actual upper frame end(10steps), not at an artificial20-step reset.

## Rewards and responsibility

Upper retains the Paper1 training reward:
(5*S -10*upper_responsibility -.5*mean(pre_service_max)/800 capped at1.5)/10.
C/Wzero. In code only the backlog COST is capped at1.5, as in the successful
standalone source; means now come from actual lower steps, not the old lookup.
This intentionally preserves that version, rather than resurrecting older20dead/
C/W-.5 or the old jointTop-K reward.

Lower data terms retain V10: -Bmax_after/2000 +covered-union-P8(prebacklog)/2000,
+.5*(.95*Phi(next)-Phi(current)), -.1perout-of-bounds UAV,
-700*SOCshortfall, and one-time -(15+1.875*d/1800)failure penalty.
Phi=exp(-max(nearest-serving-to-shared-oldest distance-173.2,0)/1800).
Policy observations/potential do not use actual backlog; collection reward does.

The confirmed joint reference rule replaces the standalone assumption that all
failures belong to the lower policy. At actual frame start, compareSOC to an
optimistic lower bound and the half-inward reference service+return budget+1%margin.
Below optimistic bound ->upper1/lower0; reference-feasible ->upper0/lower1;
gray region ->.5/.5. Mid-frame depletion and failed allocated returns ->upper1.
The lower one-time and continuous deficit costs use its share; the upper explicit
death cost uses its share. Cost shares sum1; no duplicate unweighted death cost.
A lower-only failure gets no explicit upper death fee, but real termination and
lost future reward remain. This is not a proof of causal independence.

Retain the earlier joint absorbing-failure convention to avoid profitable early
termination under negative backlog reward: the final lower transition gets a
virtual no-collection future-backlog tail, discounted at.95 through the remaining
joint horizon, weighted by the mean lower share. This is logged as terminal_tail,
not simulated time, does not consume RNG, and is not added to upper reward. It is
applied identically in training/eval. Upper-only failures have zero lower tail.

## Replay, PPO and updates

Upper rollout1024frames accumulates across short/dead/100frame episode resets.
An episode end masks TD bootstrap and GAE exactly as the Paper1 implementation;
a live rollout boundary bootstraps critic. gamma/lambda.95/.95; entropy.01constant;
4epochs, all1024frames shuffled each epoch in128frame minibatches, clip.2,
actor/criticLR1e-4, grads.5/2, MSEvaluecoefficient.5, rewardscale1. No KLstop.
Numerical reference tests use full1024rollout and confirm exactly matchingCPU
probabilities/GAE/returntargets/updated parameters.

Lower retains SACgamma.95,tau.005,LR3e-4,256batch,learningstarts1024,
capacity100k,autoalpha(initial.05),maxgrad1. Epsilon.8->.1over100k actual lowersteps;
exploration branch25%uniform50%greedy25%actor, outside branch actor sample.
Same shared-goal greedy direction and bound. Eval actor mean only.

Each ordinary lower transition updates once after warmup. At actual frame
boundaries, the final transition is deferred until the next upper allocation so
replay and potential see the correct next serving set. No fake action/observation
for docked UAVs. At physical failure, terminal flag1andPhi(next)=0. At100frame
truncation, lower preserves physical successor and bootstraps as standalone lower;
upper masks that finite horizon per historical PPO. These are deliberate distinct
learning horizons, not an accidental frame-as-terminal bug.

Staged schedule from the earlier joint agreement: after250000actual SACoptimizer
updates, lower updates once per upper1024frame PPOupdate; collection/replay continue.
The threshold is not250000UAVactions,episodes or frames. Both policies keep learning.
No policy automatically freezes. Checkpoint carries partialrollout/pendingexperience,
RNG/environment/replay/optimizer/stage counters; exactresume tested.
