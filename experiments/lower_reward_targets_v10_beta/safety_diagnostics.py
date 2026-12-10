"""Read-only physical-event diagnostics; never changes physics or reward."""
VERSION='v10_safety_logging_v1'
SERVING,RETURNING,STOPPED=0,1,5

def events_for_row(row, step_seconds=60., check_every=20):
    """Use pre-reset status transitions, NOT penalty IDs, to identify deaths.

    A prior unsafe check may already have charged the one-time penalty. A later
    actual return death must still be counted even if return_failed_ids is empty.
    Event time is known to a physical step, not an exact intra-step second.
    """
    events=[]
    before=row['status_before'];after=row['status_after']
    actual={u for u,(a,b) in enumerate(zip(before,after)) if a!=STOPPED and b==STOPPED}
    checked=set(row.get('checked_ids',[]));required=row.get('required_return_soc',[0.]*len(before))
    unsafe={u for u in checked if row['soc_after'][u]<required[u]}
    for u in sorted(actual|unsafe):
        if u in actual:
            kind='return_depletion' if before[u]==RETURNING else 'serving_depletion'
        else:kind='unsafe_return_check'
        step=int(row['step'])
        events.append(dict(event_type=kind,actual_death=u in actual,uav_id=int(u),episode_step=step,
            cycle_index=(step-1)//check_every+1,cycle_step=(step-1)%check_every+1,
            time_interval_sec=[(step-1)*step_seconds,step*step_seconds],time_resolution='physical_step',
            position_before_m=list(row['position_before'][u]),position_m=list(row['position_after'][u]),
            soc_before=float(row['soc_before'][u]),soc_after=float(row['soc_after'][u]),
            status_before=int(before[u]),status_after=int(after[u]),
            required_return_soc=float(required[u]),energy_deficit_soc=float(row.get('energy_deficit_soc',[0.]*len(before))[u]),
            one_time_penalty_charged=u in row.get('penalty_ids',[]),
            avoidable_serving_depletion=u in row.get('avoidable_depleted_ids',[]),
            cycle_reset_after_step=bool(row.get('cycle_reset',False)),diagnostics_version=VERSION))
    return events

def summarize_safety(rows, step_seconds=60., check_every=20):
    events=[e for r in rows for e in events_for_row(r,step_seconds,check_every)]
    deaths=[e for e in events if e['actual_death']];unsafe=[e for e in events if not e['actual_death']]
    return dict(death_count=len(deaths),serving_death_count=sum(e['event_type']=='serving_depletion' for e in deaths),
        return_death_count=sum(e['event_type']=='return_depletion' for e in deaths),
        unsafe_check_count=len(unsafe),unsafe_check_penalized_count=sum(e['one_time_penalty_charged'] for e in unsafe),
        episode_had_death=bool(deaths),first_death_step=deaths[0]['episode_step'] if deaths else None,
        unique_dead_uavs=sorted({e['uav_id'] for e in deaths}),diagnostics_version=VERSION)
