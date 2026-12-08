"""Objective diagnostics, not a substitute for listening or musical taste."""
from collections import Counter
from statistics import median
from arrangement import role,collision_cost,lead_program


def summarize(notes):
    notes=tuple(notes)
    if not notes:
        return {"notes":0,"duration_seconds":0,"peak_polyphony":0}
    duration=max(n.end for n in notes)
    pitched=[n for n in notes if n.program!=128]
    edges=[]
    for n in pitched:
        edges.extend([(n.start,1),(n.end,-1)])
    active=peak=0
    for _,d in sorted(edges):
        active+=d
        peak=max(peak,active)
    pad_seconds=sum(n.duration for n in pitched if role(n.program)=="pad")
    clashes=0.
    for i,n in enumerate(pitched):
        for other in pitched[:i]:
            if collision_cost(n,other)>2:
                clashes+=max(0,min(n.end,other.end)-max(n.start,other.start))
    lead=lead_program(notes)
    lead_notes=[n for n in pitched if n.program==lead]
    return {
        "notes":len(notes),
        "duration_seconds":round(duration,3),
        "notes_per_second":round(len(notes)/max(.001,duration),3),
        "peak_polyphony":peak,
        "program_counts":dict(sorted(Counter(n.program for n in notes).items())),
        "median_note_seconds":round(median(n.duration for n in notes),3),
        "pad_voice_seconds_per_second":round(pad_seconds/max(.001,duration),3),
        "low_collision_pair_seconds":round(clashes,3),
        "lead_program":lead,
        "lead_pitch_span":max(n.pitch for n in lead_notes)-min(n.pitch for n in lead_notes) if lead_notes else None,
        "locked_notes":sum(n.locked for n in notes),
    }
