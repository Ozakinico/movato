"""Build score context without invoking a model. Time remains canonical in Event."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TrackPlan:
    program: int
    center: int
    max_polyphony: int


def plans(programs):
    result=[]
    for p in dict.fromkeys(programs):
        if not 0<=p<=127:
            raise ValueError("MIDI-GPT generated programs must be pitched GM programs 0–127")
        if 32<=p<=39:
            result.append(TrackPlan(p,43,1))
        elif 48<=p<=55 or 88<=p<=95:
            result.append(TrackPlan(p,60,3))
        else:
            result.append(TrackPlan(p,68 if not result else 60,1 if not result else 2))
    if not result or len(result)>4:
        raise ValueError("choose 1–4 different GM programs")
    return result


def context_events(events, bars, bpm, resolution=480):
    """Return pitch/program/tick tuples for the model only; never mutate original events."""
    total=bars*resolution*4
    scale=resolution*bpm/60
    output=[]
    for n in events:
        # Drum context is intentionally deferred; current model probe uses pitched voices.
        if n.program==128:
            continue
        t=round(n.start*scale)
        if not 0<=t<total:
            continue
        bar,onset=divmod(t,resolution*4)
        duration=min(resolution*4-onset,max(1,round(n.duration*scale)))
        output.append((n.program,bar,onset,duration,n.pitch,n.velocity))
    return output
