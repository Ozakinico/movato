"""Independent movato arranger. Soft interval costs inspired by MusicLang counterpoint.
Unlike strict diatonic counterpoint, use chromatic MIDI distances, preserve passing notes,
and protect locked input. MIDI-GPT's extracted MIT pitch-shape method scores register.
"""
from dataclasses import replace
from vendor.midigpt_controls import pitch_shape_weight


def overlaps(a,b):
    return min(a.end,b.end)-max(a.start,b.start) > .008


def duplicate(a,b):
    return a.program==b.program and a.pitch==b.pitch and min(a.end,b.end)>max(a.start,b.start)+1e-9


def role(program):
    if program==128:
        return "drums"
    if 32<=program<=39:
        return "bass"
    if 88<=program<=95 or 48<=program<=55:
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
    allow=set(sorted(activity,key=lambda p:(-activity[p],p))[:remaining])|locked_programs|{128}
    notes=sorted(generated,key=lambda n:(n.start, -n.velocity, n.program, n.pitch))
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
        gain={"bass":.88,"pad":.48,"drums":.75,"pitched":.95}[r]
        duration=n.duration
        if r=="pad":
            # No permanent loud background drone; give the phrase room.
            duration=min(duration,1.15 if profile=="calm" else .65)
        elif profile=="drive" and r!="drums":
            duration*=.78
        elif profile=="calm" and r=="pitched":
            duration*=.92
        if profile=="drive":
            gain*=1.08
        elif profile=="calm":
            gain*=.82
        candidate=replace(n,duration=max(.025,duration),velocity=max(1,min(127,round(n.velocity*gain))))
        simultaneous=[x for x in selected if overlaps(candidate,x)]
        if sum(x.program!=128 for x in simultaneous)>= (5 if profile=="drive" else 4) and r!="drums":
            continue
        cost=sum(collision_cost(candidate,x) for x in simultaneous)
        # Register is a soft weight, not a blanket scale or dissonance ban.
        center=43 if r=="bass" else 64
        register=pitch_shape_weight({"type":"normal","mean":center,"std":15},candidate.pitch)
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
