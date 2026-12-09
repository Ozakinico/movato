"""Shared musical grid for live accompaniment and deliberate percussion input.
Quantization applies to generated material and opted-in rhythmic input only.
Human melodic input remains immediate.
"""
from dataclasses import replace
import math
from events import Event

def slots(beats,swing=0.):
    """Four subdivisions per beat; optional swing moves the middle subdivision."""
    out=[]
    for a,b in zip(beats,beats[1:]):
        for fraction in (0.,.25,.5+swing,.75+swing/2):
            out.append(a+(b-a)*fraction)
    return tuple(out)

def phrase_slots(phrase):
    return slots(phrase.beats,phrase.intent.swing)

def next_slot(phrases,now,lead=.035,future_intent=None):
    """Next playable subdivision, not a past beat. Extrapolate one beat at a
    phrase boundary, using the last known tempo. Never fire off the grid."""
    phrases=tuple(p for p in phrases if p is not None)
    if not phrases: return None
    candidates=sorted({t for p in phrases for t in phrase_slots(p)})
    last=max(phrases,key=lambda p:p.beats[-1] if p.beats else -1)
    if len(last.beats)>=2:
        b=last.beats[-1]
        intent=future_intent or last.intent
        step=60/intent.bpm
        candidates.extend(slots((b,b+step),intent.swing))
    return next((t for t in candidates if t>=now+lead),None)

def align_generated(notes,phrase):
    """Snap generated onsets to the shared sixteenth grid, keeping pitch,
    velocity and duration as far as the phrase permits."""
    grid=tuple(t-phrase.origin for t in phrase_slots(phrase))
    if not grid: return tuple(notes)
    out=[]
    for n in notes:
        if n.locked:
            out.append(n);continue
        if n.start>=phrase.seconds: continue
        t=min(grid,key=lambda t:abs(t-n.start))
        out.append(replace(n,start=max(0.,t),duration=min(n.duration,phrase.seconds-t)))
    return tuple(out)

def accompaniment(phrase,ensemble="compact"):
    """Sparse four-beat foundation. Vary color, density, accent with intent.
    No independent random drum clock; all attacks are on the phrase grid."""
    v=phrase.intent
    beat=60/v.bpm
    grid=phrase_slots(phrase)
    result=[]
    orchestral=ensemble in ("chamber","orchestral")
    def put(i,pitch,vel):
        if i>=len(grid):return
        t=grid[i]-phrase.origin
        duration=min(.10,beat*.15,phrase.seconds-t)
        if duration>0:
            result.append(Event(t,duration,pitch,128,max(1,min(127,round(vel)))))
    for bar in range(len(grid)//16):
        base=bar*16
        # Kick and snare provide the perceptible pulse, including without input.
        for i in (0,8): put(base+i,36,53+35*v.energy)
        for i in (4,12): put(base+i,38,46+34*v.energy)
        # Quiet acoustic colors; never fill every subdivision by default.
        for i in range(0,16,4 if orchestral or v.density<.55 else 2):
            put(base+i,42,24+22*v.energy+(6 if i%4==0 else 0))
        if v.energy>.74 and v.density>.65:
            put(base+10,36,45+25*v.energy)
    return tuple(result)

def merge_history(notes,direct,tolerance=.018):
    """Prefer the user's quantized drum event over an automatic duplicate."""
    return tuple(n for n in notes if not (n.program==128 and any(
        x.program==128 and x.pitch==n.pitch and abs(x.start-n.start)<=tolerance for x in direct)))+tuple(direct)

def beat_indicator(phrase,now):
    if phrase is None or len(phrase.beats)<2: return None,0.
    for i,(a,b) in enumerate(zip(phrase.beats,phrase.beats[1:])):
        if a<=now<b:
            return i%4,(now-a)/(b-a)
    return None,0.
