"""Preserve learned multi-instrument note sequences in the notation core.

No pitch rewriting, chord substitution, interval histogram or rule-composed
replacement. Generated notes alone may be quantized, clipped or omitted for
explicit MIDI/score constraints. Report all such changes.
"""
from dataclasses import replace,asdict
from collections import defaultdict
from statistics import median
import math
from score_core import Score,Voice,Tempo,TempoMap,PPQ,tied_note,rest_span,sounding
from events import Event

def clean_raw(notes,seconds,programs):
    groups=defaultdict(list);excluded=0;trimmed=0
    for n in notes:
        if n.program not in programs or n.start>=seconds:
            if n.locked:raise ValueError('locked event outside selected ensemble/time')
            excluded+=1;continue
        if n.end>seconds+1e-8:
            if n.locked:raise ValueError('locked note exceeds score')
            n=replace(n,duration=seconds-n.start);trimmed+=1
        groups[n.program,n.pitch].append(n)
    out=[]
    for group in groups.values():
        selected=[]
        for n in sorted(group,key=lambda x:(x.start,not x.locked,-x.duration)):
            if selected and selected[-1].end>n.start+1e-9:
                old=selected[-1]
                if old.locked and n.locked:raise ValueError('ambiguous overlapping locked note')
                if old.locked:excluded+=1;continue
                if old.start>=n.start-1e-8:
                    if n.locked:selected.pop();excluded+=1
                    else:excluded+=1;continue
                else:selected[-1]=replace(old,duration=n.start-old.start);trimmed+=1
            selected.append(n)
        out.extend(selected)
    return tuple(sorted(out,key=lambda n:(n.start,n.program,n.pitch))),dict(excluded=excluded,trimmed=trimmed)

def to_score(notes,bars,bpm,meter,key,programs,*,grid=240):
    if grid not in (240,480):raise ValueError('grid must be 16th or eighth')
    total=bars*meter.ticks;factor=bpm*PPQ/60
    entries=defaultdict(list);dropped=0;errors=[];duration_errors=[]
    for n in notes:
        a=round(n.start*factor/grid)*grid
        b=round(n.end*factor/grid)*grid
        if n.locked:
            if abs(a-n.start*factor)>1e-6 or abs(b-n.end*factor)>1e-6:
                raise ValueError('off-grid locked input requires the direct event path')
        if a>=total:
            if n.locked:raise ValueError('locked note outside score')
            dropped+=1;continue
        b=min(total,max(a+grid,b))
        errors.append(abs(a/factor-n.start));duration_errors.append(abs((b-a)/factor-n.duration))
        entries[n.program].append((a,b,n))
    # Allocate separate monophonic lanes, preserving chords rather than choosing
    # one note per onset. Reserve one lane for each active program before extras.
    lanes={p:[] for p in programs if entries[p]}
    for p in lanes:
        for a,b,n in sorted(entries[p],key=lambda x:(x[0],not x[2].locked,x[2].pitch)):
            choices=[i for i,v in enumerate(lanes[p]) if v[-1][1]<=a]
            if choices:
                i=min(choices,key=lambda i:abs(lanes[p][i][-1][2].pitch-n.pitch))
                lanes[p][i].append((a,b,n))
            else:lanes[p].append([(a,b,n)])
    selected=[(p,v[0]) for p,v in lanes.items() if v]
    extras=[(p,x) for p,v in lanes.items() for x in v[1:]]
    extras.sort(key=lambda x:(not any(n.locked for _,_,n in x[1]),-sum(b-a for a,b,_ in x[1])))
    keep=extras[:max(0,15-len(selected))]
    for p,lane in extras[len(keep):]:
        if any(n.locked for _,_,n in lane):raise ValueError('locked notes exceed MIDI voice budget')
        dropped+=len(lane)
    selected+=keep
    if not selected:raise RuntimeError('model returned no usable notes')
    voices=[];numbers=defaultdict(int)
    for p,lane in selected:
        numbers[p]+=1
        role='lead' if p==programs[0] else 'bass' if p==programs[1] else 'inner' if p==programs[2] else 'color'
        name=f'{role} {p}.{numbers[p]}'
        seq=[];cursor=0
        for a,b,n in lane:
            if a>cursor:seq.extend(rest_span(cursor,a-cursor,meter,role='rest'))
            seq.extend(tied_note(a,b-a,n.pitch,meter,velocity=n.velocity,articulation='tenuto',
                role=role,locked=n.locked,intent='sustain'))
            cursor=b
        if cursor<total:seq.extend(rest_span(cursor,total-cursor,meter,role='rest'))
        voices.append(Voice(name,p,tuple(seq)))
    score=Score(meter,TempoMap((Tempo(0,bpm),)),bars,tuple(voices),key.name,key.mode)
    count=sum(1 for v in score.voices for _ in sounding(v))
    report=dict(input_notes=len(notes),score_notes=count,dropped=dropped,
        retained_fraction=count/max(1,len(notes)),median_onset_shift_ms=round(median(errors)*1000,2) if errors else None,
        max_onset_shift_ms=round(max(errors)*1000,2) if errors else None,
        median_duration_shift_ms=round(median(duration_errors)*1000,2) if duration_errors else None,
        pitch_changes=0,voice_count=len(voices),programs_used=sorted({v.program for v in voices}),
        key_hint_only=True)
    return score,report

def role_priors(programs):
    from orchestration import RANGES
    defaults=((55,88,.26),(30,55,.32),(45,77,.05))
    result={}
    for i,p in enumerate(programs):
        lo,hi,bias=defaults[i] if i<3 else (52,88,-.10)
        if p in RANGES:
            a,b=RANGES[p];lo=max(a,lo);hi=min(b,hi)
            if lo>hi:lo,hi=a,b
        result[p]=(lo,hi,bias)
    return result

def rank_block(notes,seconds,bpm,programs,*,roles=True):
    # Compare completed *model* candidates. No synthetic notes are added.
    # Prefer usable pulse and coverage, avoid dense overlapping low notes.
    if not notes:return 100.,{}
    beat=60/bpm
    grid=[abs(n.start/beat*4-round(n.start/beat*4))/4 for n in notes]
    used={n.program for n in notes}
    occupied={min(7,int(n.start/seconds*8)) for n in notes}
    count=len(notes);rate=count/(seconds/beat)
    low_collision=0
    for i,n in enumerate(notes):
        if n.pitch>=55:continue
        low_collision+=sum(x.start<n.end and x.end>n.start and 0<abs(x.pitch-n.pitch)<=2 for x in notes[:i])
    # No mandatory chord sequence, scale filtering or density target.
    score=1.5*sum(grid)/count+.16*(8-len(occupied))+.18*max(0,2-len(used))
    score+=.12*max(0,rate-8)+.3*low_collision/max(1,count)
    prior=role_priors(programs)
    outside=sum(not prior[n.program][0]<=n.pitch<=prior[n.program][1] for n in notes if n.program in prior)
    if roles:
        score+=.24*(programs[0] not in used)+.28*(programs[1] not in used)+.7*outside/max(1,count)
    return score,dict(notes=count,programs=sorted(used),occupied_eighths=len(occupied),grid_error_beats=sum(grid)/count,
        low_register_collisions=low_collision,notes_outside_preferred_range=outside,lead_present=programs[0] in used,bass_present=programs[1] in used)

def generate_music(model,bars,bpm,meter,key,programs,intents,seed,*,candidates=2,anchors=(),block_bars=4,profile='balanced'):
    if not 1<=candidates<=4 or not 1<=block_bars<=8:raise ValueError('invalid generation window/candidates')
    programs=tuple(programs)
    if not 3<=len(programs)<=8 or len(set(programs))!=len(programs):raise ValueError('choose 3–8 distinct programs')
    duration=meter.numerator*60/bpm;block_bars=min(block_bars,max(1,int(23/duration)))
    if len(intents)!=bars:raise ValueError('one intent per measure')
    tick_seconds=60/(bpm*PPQ)
    out=[];trace=[]
    for start in range(0,bars,block_bars):
        nbar=min(block_bars,bars-start);span=nbar*duration;origin=start*duration
        p=intents[start+nbar//2]
        hlen=min(origin,8.,29.8-span);cut=origin-hlen
        history=tuple(replace(n,start=max(n.start,cut)-cut,duration=min(n.end,origin)-max(n.start,cut))
            for n in out if min(n.end,origin)>max(n.start,cut))
        # Conditioning is exact score material; not a statistical reduction.
        # Only the offline score-derived anchor path is supported in this trial.
        first_tick=start*meter.ticks;last_tick=(start+nbar)*meter.ticks
        locked=tuple(replace(n,start=(round(n.start/tick_seconds)-first_tick)*tick_seconds) for n in anchors
            if first_tick<=round(n.start/tick_seconds)<last_tick)
        if any(n.end>span+1e-6 for n in locked):raise ValueError('anchor crosses model window; split source at bar boundary')
        allowed=tuple(x for x in programs if not anchors or x!=programs[0])
        choices=[]
        for i in range(candidates):
            raw=model.generate(span,(seed+104729*start+7919*i)%2**32,locked=locked,programs=allowed,
                profile=profile,bpm=bpm,tonal=(key.tonic,key.mode),history=history,history_seconds=hlen,
                density=p.rhythm.density,flow=p.rhythm.flow,articulation=1-p.rhythm.flow,tension=p.tension,
                max_events=min(512,55*nbar),top_p=.94,program_priors=role_priors(programs) if profile!='raw' else None)
            raw=tuple(x for x in raw if x.program in allowed and not x.locked)
            cleaned,edits=clean_raw(raw+locked,span,programs)
            cost,metrics=rank_block(cleaned,span,bpm,programs,roles=profile!='raw')
            # Infill must produce something other than the input anchors.
            if not raw:cost+=100
            choices.append((cost,cleaned,dict(metrics,**edits,cost=cost,model_notes=len(raw))))
        idx=min(range(len(choices)),key=lambda i:choices[i][0])
        _,chosen,diag=choices[idx]
        if not diag['model_notes']:raise RuntimeError('model returned no generated material; no silent fallback')
        out.extend(replace(n,start=n.start+origin) for n in chosen)
        trace.append(dict(start_measure=start+1,bars=nbar,chosen=idx,candidates=[x[2] for x in choices],history_seconds=hlen,anchor_notes=len(locked)))
    return tuple(out),trace

def learned_anchors(model,bars,bpm,meter,key,program,intents,seed,*,candidates=2,block_bars=4):
    """Generate the actual melody with the learned model, then freeze it for
    multitrack infill. One instrument/one line is an explicit user mode.
    Quantization and discarded overlapping candidates are reported."""
    if not 1<=candidates<=4 or not 1<=block_bars<=8:raise ValueError('invalid window')
    seconds_per_bar=meter.numerator*60/bpm
    block_bars=min(block_bars,max(1,int(23/seconds_per_bar)))
    factor=bpm*PPQ/60
    out=[];trace=[]
    for start in range(0,bars,block_bars):
        count=min(block_bars,bars-start);span=count*seconds_per_bar;origin=start*seconds_per_bar
        p=intents[start+count//2]
        hlen=min(origin,8.,29.8-span);cut=origin-hlen
        history=tuple(replace(n,start=max(cut,n.start)-cut,duration=min(n.end,origin)-max(cut,n.start))
            for n in out if min(n.end,origin)>max(cut,n.start))
        choices=[]
        for trial in range(candidates):
            raw=model.generate(span,(seed+start*65537+trial*313)%2**32,programs=(program,),profile='lead',
                bpm=bpm,tonal=(key.tonic,key.mode),history=history,history_seconds=hlen,density=p.rhythm.density,
                flow=p.rhythm.flow,articulation=1-p.rhythm.flow,max_events=min(160,32*count),
                program_priors=role_priors((program,)))
            # Quantize to score ticks, preserve pitches. Choose the longest
            # note at a shared onset, and skip overlapping notes rather than
            # invent new pitches or shorten the previous structural note.
            total=count*meter.ticks;line=[];cursor=0
            for n in sorted(raw,key=lambda x:(round(x.start*factor/240),-x.duration,x.pitch)):
                if n.program!=program:continue
                a=round(n.start*factor/240)*240
                b=min(total,max(a+240,round(n.end*factor/240)*240))
                if a<cursor or a>=total:continue
                line.append(Event(a/factor,(b-a)/factor,n.pitch,program,n.velocity,True));cursor=b
            coverage=sum(n.duration for n in line)/span
            intervals=[abs(b.pitch-a.pitch) for a,b in zip(line,line[1:])]
            span_pitch=max((n.pitch for n in line),default=0)-min((n.pitch for n in line),default=0)
            loss=len(raw)-len(line)
            occupied=len({min(count-1,int(n.start/seconds_per_bar)) for n in line})
            cost=1.5*(1-min(1.,coverage))+.5*(count-occupied)+.12*loss/max(1,len(raw))
            cost+=.5*sum(x>7 for x in intervals)/max(1,len(intervals))+.08*max(0,4-span_pitch)
            if len(line)<2:cost+=10
            choices.append((cost,tuple(line),dict(raw_notes=len(raw),retained=len(line),coverage=coverage,cost=cost)))
        i=min(range(len(choices)),key=lambda i:choices[i][0])
        _,line,_=choices[i]
        if not line:raise RuntimeError('learned foreground is empty')
        out.extend(replace(n,start=n.start+origin) for n in line)
        trace.append(dict(start_measure=start+1,bars=count,chosen=i,candidates=[x[2] for x in choices]))
    return tuple(out),trace
