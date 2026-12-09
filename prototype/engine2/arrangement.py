"""Independent movato arranger. Soft interval costs inspired by MusicLang counterpoint.
Unlike strict diatonic counterpoint, use chromatic MIDI distances, preserve passing notes,
and protect locked input. MIDI-GPT's extracted MIT pitch-shape method scores register.
"""
from dataclasses import replace
from statistics import median
from vendor.midigpt_controls import pitch_shape_weight


def overlaps(a,b):
    return min(a.end,b.end)-max(a.start,b.start) > .008


def duplicate(a,b):
    return a.program==b.program and a.pitch==b.pitch and min(a.end,b.end)>max(a.start,b.start)+1e-9


def role(program):
    if program==128:
        return "drums"
    if 32<=program<=39 or program==43:
        return "bass"
    if 88<=program<=95 or 48<=program<=51:
        return "pad"
    return "pitched"


def collision_cost(a,b):
    if a.program==128 or b.program==128 or not overlaps(a,b):
        return 0.
    d=abs(a.pitch-b.pitch)
    # Close low-register notes cause far more masking than upper-register tensions.
    if d==0:
        return 3. if a.program==b.program else 1.8
    if d<=2 and min(a.pitch,b.pitch)<60:
        return 2.5
    if d<=2:
        return .8
    return 0.


def lead_program(notes):
    """Heuristic foreground estimate. Never changes an explicitly locked voice."""
    groups={}
    for n in notes:
        if role(n.program)=="pitched":
            groups.setdefault(n.program,[]).append(n)
    if not groups:
        return None
    def score(program):
        ns=groups[program]
        onsets=len({round(n.start/.04) for n in ns})
        mono=onsets/len(ns)
        return 1.7*mono+median(n.pitch for n in ns)/96+.15*min(1,onsets/8)
    return max(groups,key=lambda p:(score(p),-p))


def peak_during(candidate, others):
    """Actual maximum pitched concurrency during candidate lifetime, not count of all intersecting notes."""
    edges=[]
    for n in others:
        if n.program==128:
            continue
        a,b=max(n.start,candidate.start),min(n.end,candidate.end)
        if b>a+1e-9:
            edges.extend([(a,1),(b,-1)])
    active=peak=0
    for _,delta in sorted(edges): # note-off precedes note-on at identical time
        active+=delta
        peak=max(peak,active)
    return peak


def arrange(generated, locked=(), profile="balanced", max_programs=6):
    if profile not in ("calm","balanced","drive","raw"):
        raise ValueError("invalid arrangement profile")
    generated=tuple(generated)
    locked=tuple(replace(n,locked=True) for n in locked)
    if len({n.program for n in locked if n.program!=128})>15:
        raise ValueError("too many locked MIDI programs")
    # Preserve every explicit note; generated counterparts never replace it.
    selected=list(locked)
    locked_programs={n.program for n in locked}
    remaining=max(0,min(max_programs,15)-len(locked_programs-{128}))
    activity={}
    for n in generated:
        if n.program not in locked_programs and n.program!=128:
            activity[n.program]=activity.get(n.program,0)+1
    lead=lead_program(generated)
    if profile=="raw":
        ranked=sorted(activity,key=lambda p:(-activity[p],p))
    else:
        ranked=sorted(activity,key=lambda p:(p!=lead,role(p)!="bass",-activity[p],p))
    allow=set(ranked[:remaining])|locked_programs|{128}
    def priority(n):
        if profile=="raw":
            return (0,n.start,-n.velocity,n.program,n.pitch)
        rank=0 if n.program==lead else {"bass":1,"drums":2,"pitched":3,"pad":4}[role(n.program)]
        return (rank,n.start,-n.velocity,n.program,-n.pitch)
    notes=sorted(generated,key=priority)
    for n in notes:
        if n.program not in allow or n.locked:
            continue
        # Model control notes or generated copies cannot double the explicit note.
        if any(duplicate(n,x) for x in selected):
            continue
        if profile=="raw":
            selected.append(n)
            continue
        r=role(n.program)
        gain={"bass":.78,"pad":.40,"drums":.75,"pitched":.72}[r]
        if n.program==lead:
            gain=1.0
        duration=n.duration
        if r=="pad":
            # No permanent loud background drone; give the phrase room.
            duration=min(duration,1.6 if profile=="calm" else .75)
        elif profile=="drive" and r!="drums":
            duration*=.78
        elif profile=="calm" and r=="pitched":
            duration*=.92
        if profile=="drive":
            gain*=1.08
        elif profile=="calm":
            gain*=.82
        candidate=replace(n,duration=min(n.duration,max(.025,duration)),velocity=max(1,min(127,round(n.velocity*gain))))
        simultaneous=[x for x in selected if overlaps(candidate,x)]
        if peak_during(candidate,simultaneous)>= (5 if profile=="drive" else 4) and r!="drums":
            continue
        cost=sum(collision_cost(candidate,x) for x in simultaneous)
        # Register is a soft weight, not a blanket scale or dissonance ban.
        center=43 if r=="bass" else 64
        register=pitch_shape_weight({"type":"normal","mean":center,"std":15},candidate.pitch)
        if r=="pad" and peak_during(candidate,[x for x in simultaneous if role(x.program)=="pad"])>=2:
            continue
        # Preserve a learned foreground contour unless it clashes with an explicit input.
        if n.program==lead and not any(x.locked for x in simultaneous):
            cost=0.
        if cost>2.4 and r!="drums":
            alternatives=[]
            for shift in (-12,12):
                p=candidate.pitch+shift
                if 24<=p<=96:
                    c=replace(candidate,pitch=p)
                    if any(duplicate(c,x) for x in simultaneous):
                        continue
                    score=sum(collision_cost(c,x) for x in simultaneous)+.65*(1-pitch_shape_weight({"type":"normal","mean":center,"std":15},p))
                    alternatives.append((score,c))
            if alternatives:
                best,alt=min(alternatives,key=lambda x:x[0])
                if best+.4<cost+.65*(1-register):
                    candidate=alt
                    cost=sum(collision_cost(candidate,x) for x in simultaneous)
            if cost>2.4:
                continue
        # Octave relocation and minimum duration can create a new duplicate.
        if any(duplicate(candidate,x) for x in selected):
            continue
        selected.append(candidate)
    return sorted(selected,key=lambda n:(n.start,n.program,n.pitch,not n.locked))
