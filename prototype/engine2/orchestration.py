"""Role-aware live orchestration, independent of the model and sample bank.
Retain learned rhythms and contour; avoid filling silence by duplicating voices.
All ranges are conservative sounding MIDI ranges, not hard instrument limits.
"""
from dataclasses import replace
from collections import defaultdict
from arrangement import duplicate,collision_cost,peak_during

RANGES={
    40:(55,93),41:(48,86),42:(36,76),43:(28,60),
    46:(36,91),48:(48,88),60:(41,77),61:(48,84),
    68:(58,88),69:(52,82),70:(34,70),71:(50,90),73:(60,96),
}

def voice_role(program,programs):
    if program==128: return "drums"
    if program not in programs: return "external"
    return ("lead","bass","harmony")[programs.index(program)] if program in programs[:3] else "color"

def pitch_candidates(note,programs):
    role=voice_role(note.program,programs)
    low,high=RANGES.get(note.program,{"lead":(50,90),"bass":(30,55),
        "harmony":(45,78),"color":(48,90)}.get(role,(0,127)))
    pitches=[p for p in range(low,high+1) if p%12==note.pitch%12]
    return pitches or [note.pitch]

def orchestrate(notes,programs,intent,*,theme=(),context=(),seconds=None):
    """Keep locked events unchanged. Treat a recalled motif as protected internal
    material, but not a user lock in the return value. Prioritize lead and bass.
    No added doubling or hard scale mask. Context provides previous voice targets.
    """
    notes=tuple(notes)
    explicit=[n for n in notes if n.locked]
    protected=explicit+[n for n in theme if not any(duplicate(n,x) for x in explicit)]
    selected=list(protected)
    previous={}
    for n in sorted(context,key=lambda n:n.end):
        previous[n.program]=n.pitch
    limits={"lead":1,"bass":1,"harmony":3,"color":1}
    priority={"lead":0,"bass":1,"harmony":2,"color":3}
    cap=max(3,min(8,round(4+4*intent.density)))
    # Protect the strongest foreground at an identical onset, but allow intentional rests.
    for n in sorted((n for n in notes if not n.locked and n.program in programs),
                    key=lambda n:(priority[voice_role(n.program,programs)],n.start,-n.velocity,-n.pitch)):
        role=voice_role(n.program,programs)
        if seconds is not None:
            if n.start>=seconds: continue
            n=replace(n,duration=min(n.duration,seconds-n.start))
        if any(duplicate(n,x) for x in protected): continue
        same=[x for x in selected if x.program==n.program]
        if peak_during(n,same)>=limits[role]: continue
        if peak_during(n,selected)>=cap: continue
        # A recalled motif transferred to a color voice becomes the foreground.
        # Leave its attacks clear rather than doubling on the nominal lead.
        if role=='lead' and any(x.program!=programs[0] and min(x.end,n.end)>max(x.start,n.start) for x in theme):
            continue
        if role=="color":
            # Decorative colors leave room at low energy. No fixed rhythmic pattern.
            if (intent.energy<.32 or intent.density<.28) and any(x.program==programs[0] and min(n.end,x.end)>max(n.start,x.start) for x in selected):
                continue
        lead=[x for x in selected if x.program==programs[0] and min(n.end,x.end)>max(n.start,x.start)]
        target=previous.get(n.program,n.pitch)
        def score(p):
            candidate=replace(n,pitch=p)
            masking=sum(collision_cost(candidate,x) for x in selected)
            # Upper-register counterline should not shadow the lead at the same pitch.
            shadow=sum(1.4 for x in lead if p==x.pitch) if role!="lead" else 0
            return .22*abs(p-n.pitch)+.045*abs(p-target)+masking*(.85 if intent.tension>.72 else 1.4)+shadow
        pitch=min(pitch_candidates(n,programs),key=lambda p:(score(p),abs(p-n.pitch),p))
        candidate=replace(n,pitch=pitch)
        if any(duplicate(candidate,x) for x in selected): continue
        if role!="lead" and sum(collision_cost(candidate,x) for x in selected)> (5.5 if intent.tension>.72 else 3.5):
            continue
        # The lead stays audible; secondary voices are not all scaled equally.
        gain={"lead":1.08,"bass":.90,"harmony":.82,"color":.78}[role]
        if role=="color": gain*=.72+.28*intent.energy
        if role=="harmony" and lead: gain*=.88
        candidate=replace(candidate,velocity=max(1,min(127,round(candidate.velocity*gain))))
        selected.append(candidate)
        previous[n.program]=pitch
    return sorted(selected,key=lambda n:(n.start,n.program,n.pitch))
