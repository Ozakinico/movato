"""Expression and groove processing, preserving the learned timing and all user notes."""
from dataclasses import replace
import math
from arrangement import role, lead_program, duplicate, collision_cost


def beat_accent(start,bpm,profile):
    beat=start*bpm/60
    phase=beat%1
    near_down=min(phase,1-phase)
    down=math.exp(-.5*(near_down/.12)**2)
    off=math.exp(-.5*((phase-.5)/.13)**2)
    # A phrase is shaped without forcing the model to use a preset rhythmic pattern.
    phrase=beat%16/16
    arch=math.sin(math.pi*phrase)**2
    if profile=="calm":
        return .86+.11*arch+.06*down
    if profile=="drive":
        return .80+.19*arch+.22*down+.17*off
    return .91+.10*arch+.07*down


def shape_performance(notes,bpm,profile="balanced",swing=0.):
    if profile not in ("raw","calm","balanced","drive"):
        raise ValueError("invalid profile")
    if not math.isfinite(bpm) or bpm<=0 or not 0<=swing<=.25:
        raise ValueError("invalid BPM or swing")
    notes=list(notes)
    if profile=="raw":
        return notes
    lead=lead_program(notes)
    result=[]
    for i,n in enumerate(notes):
        if n.locked:
            result.append(n)
            continue
        r=role(n.program)
        accent=beat_accent(n.start,bpm,profile)
        if r=="pad":
            # A soft background bed should not mimic every foreground accent.
            accent=.85+.15*accent
        elif n.program==lead:
            accent*=1.04
        new=replace(n,velocity=min(127,max(1,round(n.velocity*accent))))
        # Optional, explicit swing only: do not quantize timing learned by the model.
        # Delay near-eighth offbeats as a fraction of the beat, with collision guards.
        phase=(n.start*bpm/60)%1
        if swing and abs(phase-.5)<.09 and r!="pad":
            shifted=replace(new,start=new.start+swing*60/bpm)
            others=result+notes[i+1:]
            if not any(duplicate(shifted,x) for x in others):
                old_cost=sum(collision_cost(new,x) for x in others)
                new_cost=sum(collision_cost(shifted,x) for x in others)
                if new_cost<=old_cost+1e-9:
                    new=shifted
        result.append(new)
    return sorted(result,key=lambda n:(n.start,n.program,n.pitch))


def fit_phrase(notes,seconds):
    """Fit generated notes into a committed phrase after groove shaping.
    Human locks cannot be altered by this operation; incompatible locks fail loudly.
    """
    if not math.isfinite(seconds) or seconds<=0:
        raise ValueError("invalid phrase duration")
    result=[]
    for n in notes:
        if n.locked:
            if n.end>seconds+1e-9:
                raise ValueError("locked note extends beyond the phrase")
            result.append(n)
        elif n.start<seconds:
            result.append(replace(n,duration=min(n.duration,seconds-n.start)))
    return result
