"""Evaluate actual live runs separately from logical transport benchmarks.

Scheduled AI phrases are matched to completed neural requests by epoch/sequence.
Camera features, commands and dispatch are diagnostics, not acoustic latency.
"""
import argparse,json,statistics,math
from collections import Counter
from pathlib import Path

def median(values):
    return statistics.median(values) if values else None

def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1] if values else None

def key(row,phrase=False):
    return (row.get('request_epoch' if phrase else 'epoch'),row.get('sequence'))

def summarize(rows):
    if isinstance(rows,dict) and rows.get('format')=='movato-dispatch-v1':
        raise ValueError("This is a dispatch recording (--record), not a performance log (--log). AI/deadline/audio telemetry cannot be recovered from it.")
    if not isinstance(rows,list) or any(not isinstance(x,dict) for x in rows):
        raise ValueError("Expected a JSON array of live performance log events.")
    startup=[];phrases=[];inference=[];samples=[];interactions=[];last=None;pending_start=True
    config=next((x for x in rows if x.get('event')=='configuration'),{})
    modern=config.get('schema',0)>=2
    starts=0;session_ends=[];requests={};results={};errors=[];commands=[];direct=[];interruptions=[]
    for x in rows:
        if x.get('composer')=='neural-live':
            pending_start=True;starts+=1
        if 'phrase' in x:
            if pending_start:
                startup.append(x);pending_start=False
            else:phrases.append(x)
        if 'neural_request' in x:requests[key(x)]=x
        if 'neural_inference' in x:
            inference.append(x['neural_inference'])
            results[key(x)]=x
        if 'performance_sample' in x and x.get('state')=='PERFORMING' and not x.get('held'):samples.append(x)
        if 'interaction_sample' in x and not x['interaction_sample'].get('held'):interactions.append(x['interaction_sample'])
        if 'audio_flags' in x:last=x
        if 'error' in x:errors.append(x['error'])
        if 'expression_command' in x:commands.append(x['expression_command'])
        if 'direct' in x:direct.append(x)
        if 'fermata' in x or 'ending' in x or x.get('event')=='reset':interruptions.append(x)
        if x.get('event')=='session_end':session_ends.append(x)
    ai_rows=[x for x in phrases if x['phrase']=='model']
    # Match consumed AI results, excluding startup and speculative/unconsumed work.
    matched=[]
    for x in ai_rows:
        k=key(x,True)
        r=results.get(k)
        if k[0] is not None and k[1] is not None and r and r.get('accepted') and k in requests:
            matched.append((x,r['neural_inference'],requests[k]))
    rtf=[r['rtf'] for _,r,_ in matched if 'rtf' in r] if modern else [x['rtf'] for x in inference if 'rtf' in x]
    worker=[r['worker_seconds']/q['neural_request']['seconds'] for _,r,q in matched
            if 'worker_seconds' in r and q['neural_request']['seconds']>0]
    startup_keys={key(x,True) for x in startup if x.get('sequence') is not None}
    first_origin=startup[0].get('origin') if startup else None
    attempts=[]
    for k,r in results.items():
        q=requests.get(k)
        if not q or k in startup_keys:continue
        if first_origin is not None and q['neural_request'].get('target',math.inf)<=first_origin+.12:continue
        attempts.append((r['neural_inference'],q['neural_request']))
    all_rtf=[r['rtf'] for r,q in attempts if 'rtf' in r]
    all_worker=[r['worker_seconds']/q['seconds'] for r,q in attempts if 'worker_seconds' in r and q['seconds']>0]
    count=len(phrases);ai=len(ai_rows)
    track=[bool(x.get('tracked')) for x in interactions]
    fields=('energy','register','density','flow','articulation','tension','presence','bpm')
    ranges={}
    for name in fields:
        vals=[x['intent'][name] for x in interactions if name in x.get('intent',{}) and x.get('tracked')]
        if vals:ranges[name]={'min':min(vals),'max':max(vals),'range':max(vals)-min(vals)}
    drift={name:median([abs(x['intent_delta'][name]) for x in ai_rows if name in (x.get('intent_delta') or {})]) for name in fields}
    music=[x['scheduled_music'] for x in ai_rows if x.get('scheduled_music',{}).get('notes',0)>0]
    programs=Counter()
    for m in music:programs.update(m['programs'])
    total=sum(programs.values())
    strict=[bool(x['strict_tracked']) for x in interactions if 'strict_tracked' in x]
    arms=Counter(str(x['visible_arms']) for x in interactions if 'visible_arms' in x)
    raw_music=[x['raw_music'] for x in ai_rows if x.get('raw_music',{}).get('notes',0)>0]
    def voice_ratio(ms):
        valid=[m for m in ms if m.get('lead_notes',0)>0]
        n=sum(m['lead_notes'] for m in valid)
        return sum(m['doubled_lead_notes'] for m in valid)/n if n else None
    worst=next((x.get('callback_worst') for x in reversed(rows) if x.get('callback_worst')),None)
    callback_counts=[x['callback_count'] for x in rows if 'callback_count' in x]
    callback_overruns=[x['callback_overruns'] for x in rows if 'callback_overruns' in x]
    delays=[1000*x['delay'] for x in direct if 'delay' in x]
    margins=[r.get('deadline_margin_seconds') for _,r,_ in matched if r.get('deadline_margin_seconds') is not None]
    lead=[x['origin']-q['time'] for x,_,q in matched if 'origin' in x and 'time' in q]
    tasks={}
    for task in dict.fromkeys(x.get('trial_task') for x in interactions if x.get('trial_task') not in (None,'startup')):
        s=[x for x in interactions if x.get('trial_task')==task]
        ms=[x['scheduled_music'] for x in ai_rows if x.get('trial_task')==task and x.get('scheduled_music',{}).get('notes',0)>0]
        tasks[task]=dict(samples=len(s),tracked_fraction=sum(bool(x.get('tracked')) for x in s)/len(s),
            median_intent={n:median([x['intent'][n] for x in s if x.get('tracked') and n in x.get('intent',{})]) for n in fields},
            ai_phrases=len(ms),median_notes_per_second=median([x['notes_per_second'] for x in ms if x['notes_per_second'] is not None]),
            median_pitch=median([x['mean_pitch'] for x in ms if x['mean_pitch'] is not None]),
            median_note_duration_seconds=median([x['median_duration_seconds'] for x in ms if x['median_duration_seconds'] is not None]))
    # A cue can change between request and playback. Do not ascribe a
    # generated phrase to the displayed task solely because it plays then.
    task_pairs=Counter()
    for phrase,_,request in matched:
        observed=request['neural_request'].get('observed_trial_task')
        playback=phrase.get('trial_task')
        if observed and playback:task_pairs[(observed,playback)]+=1
    paired_count=sum(task_pairs.values())
    for task,summary in tasks.items():
        same=[x['scheduled_music'] for x,_,q in matched if
              q['neural_request'].get('observed_trial_task')==task and x.get('trial_task')==task
              and x.get('scheduled_music',{}).get('notes',0)>0]
        summary['same_task_ai_phrases']=len(same) if paired_count else None
        summary['same_task_median_pitch']=median([x['mean_pitch'] for x in same if x.get('mean_pitch') is not None])
        summary['same_task_median_notes_per_second']=median([x['notes_per_second'] for x in same if x.get('notes_per_second') is not None])
    seeds=[x.get('seed') for x in rows if x.get('composer')=='neural-live']
    stats=dict(schema=2 if modern else 1,preset=config.get('preset'),configuration=config,
        performance_seed=seeds[0] if len(seeds)==1 else None,
        windows=count,ai_windows=ai,ai_fraction=ai/count if count else None,
        bridge_windows=sum(x['phrase']=='bridge' for x in phrases),
        fallback_windows=sum(x['phrase']=='fallback' for x in phrases),
        startup_sources=[x['phrase'] for x in startup],sessions=starts,
        inference_windows=len(inference),matched_ai_windows=len(matched),
        median_rtf=median(rtf),p95_rtf=p95(rtf),worker_median_rtf=median(worker),worker_p95_rtf=p95(worker),
        all_attempt_median_rtf=median(all_rtf),all_attempt_worker_median_rtf=median(all_worker),
        deadline_misses=sum(not x.get('deadline_met',False) for x in inference),
        min_matched_deadline_margin_seconds=min(margins) if margins else None,
        rejected_reasons=dict(Counter(x.get('planner_reason','unknown') for x in phrases if x['phrase']!='model')),
        completion_reasons=dict(Counter(x.get('completion_reason','unknown') for x in results.values())),
        audio_flags=last.get('audio_flags') if last else None,
        audio_peak=last.get('audio_peak') if last else None,
        clipped_blocks=last.get('clipped_blocks') if last else None,
        late_events=last.get('late_events') if last else None,
        callback_peak=max((x.get('callback_peak',0.) for x in rows),default=0.),
        callback_count=max(callback_counts) if callback_counts else None,
        callback_overruns=max(callback_overruns) if callback_overruns else None,
        callback_worst=worst,
        callback_worst_relative_to_first_phrase_seconds=worst['time']-startup[0]['origin'] if worst and startup and 'origin' in startup[0] else None,
        camera_enabled=any(x.get('camera') is not None and not x.get('keyboard',False) for x in rows if 'camera' in x),
        pose_median_ms=median([x['pose_ms'] for x in samples if 'pose_ms' in x]),
        hand_median_ms=median([x['hand_ms'] for x in samples if 'hand_ms' in x]),
        frame_samples=len(samples),median_fps=median([x['performance_sample']['fps'] for x in samples if x['performance_sample']['fps'] is not None]),
        max_frame_p95_ms=max((x['performance_sample']['frame_p95_ms'] for x in samples),default=None),
        tracking_samples=len(track),tracking_fraction=sum(track)/len(track) if track else None,
        strict_tracking_fraction=sum(strict)/len(strict) if strict else None,
        visible_arm_samples=dict(arms),
        motion_feature_samples=sum(x.get('features') is not None for x in interactions),
        usable_expression_fraction=sum(x.get('features') is not None and not x.get('expression_blocked',False) for x in interactions)/len(interactions) if interactions else None,
        intent_ranges=ranges,guided_tasks=tasks,
        request_playback_task_pairs=[dict(request_task=a,playback_task=b,phrases=n) for (a,b),n in sorted(task_pairs.items())],
        same_task_fraction=sum(n for (a,b),n in task_pairs.items() if a==b)/paired_count if paired_count else None,median_absolute_intent_delta=drift,request_to_phrase_median_seconds=median(lead),
        request_to_phrase_p95_seconds=p95(lead),
        thematic_ai_phrases=sum(r.get('theme_conditioned_notes',0)>0 for _,r,_ in matched),
        conditioned_motif_notes=sum(r.get('theme_conditioned_notes',0) for _,r,_ in matched),
        new_generated_notes=sum(r.get('new_generated_notes',0) for _,r,_ in matched) if any('new_generated_notes' in r for _,r,_ in matched) else None,
        revoiced_notes=sum(x.get('render_edits',{}).get('revoiced',0) for x in ai_rows),
        raw_lead_unison_fraction=voice_ratio(raw_music),
        profile_crossings=sum(bool((x.get('intent_delta') or {}).get('profile_changed')) for x in ai_rows),
        scheduled_ai_music=dict(notes=total,programs=dict(programs),lead_unison_fraction=voice_ratio(music),
            velocity_min=min((m['velocity_min'] for m in music if m.get('velocity_min') is not None),default=None),
            velocity_max=max((m['velocity_max'] for m in music if m.get('velocity_max') is not None),default=None),
            dominant_share=max(programs.values(),default=0)/total if total else None,
            single_program_fraction=sum(len(m['programs'])==1 for m in music)/len(music) if music else None,
            short_note_fraction=sum(m['short_note_fraction']*m['notes'] for m in music)/total if total else None),
        performer_touch=last.get('performer_touch') if last else None,
        performer_pulse=last.get('performer_pulse') if last else None,
        control_submit=last.get('control_submit') if last else None,
        pulse_observations=sum(x.get('event')=='pulse_observation' for x in rows),
        pulse_tempo_changes=sum(x.get('event')=='pulse_tempo' for x in rows),
        role_redistributed_notes=sum(x.get('render_edits',{}).get('role_redistributed',0) for x in ai_rows),
        performer_strokes=sum('performer_stroke' in x for x in rows),
        lead_octave_shifts=dict(Counter(str(x.get('render_edits',{}).get('lead_octave_shift',0)) for x in ai_rows)) if config.get('register_voicing') else None,
        expression_commands=len(commands),cc11_range=[min(x['cc11'] for x in commands),max(x['cc11'] for x in commands)] if commands else None,
        direct_commands=len(direct),quantized_direct_schedule_delay_median_ms=median(delays),
        quantized_direct_schedule_delay_p95_ms=p95(delays),interruptions=len(interruptions),
        errors=errors,trial_finished=any(x.get('trial_finished') for x in session_ends),
        limitation='scheduled phrases, control observations and audio callback telemetry; not acoustic measurement or listening verdict')
    common=(count>=100 and ai/count>=.99 and stats['median_rtf'] is not None and stats['median_rtf']<=.3 and
        stats['camera_enabled'] and bool(samples) and stats['audio_flags']==0 and stats['late_events']==0 and stats['callback_peak']<1.)
    # Old logs cannot prove matching or completion; retain diagnostic values only.
    stats['target_met']=bool(common and modern and len(matched)==ai and len({key(x,True) for x in ai_rows})==ai
        and len(worker)==ai and len(rtf)==ai and stats['worker_median_rtf']<=.3
        and len(all_rtf)>=ai and len(all_worker)>=ai and stats['all_attempt_median_rtf']<=.3 and stats['all_attempt_worker_median_rtf']<=.3
        and all(r.get('deadline_met') for _,r,_ in matched)
        and not errors and starts==1 and not interruptions and stats['trial_finished']
        and bool(track) and any(track) and bool(stats['motion_feature_samples']))
    return stats

def main():
    p=argparse.ArgumentParser()
    p.add_argument('log',type=Path)
    p.add_argument('--require-target',action='store_true')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    try:
        if a.output and (a.output.resolve()==a.log.resolve() or
                (a.output.exists() and a.log.exists() and a.output.samefile(a.log))):
            raise ValueError("Summary output must not overwrite the source performance log.")
        result=summarize(json.loads(a.log.read_text()))
    except (ValueError,OSError) as exc:
        p.error(str(exc))
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if a.require_target and not result['target_met']:raise SystemExit(1)

if __name__=='__main__':main()
