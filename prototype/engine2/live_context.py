"""Musical context sketch for real-time neural continuation.

Only actual preceding notes are selected; playback is never rewritten.
Keep human input, beat accents, outer voices, recent endpoints, and
representative material for each instrument. No synthetic prompt notes.
"""
from collections import defaultdict, Counter
import math

def sketch(history,seconds,bpm,programs,density=.5):
    if seconds<=0 or not history:return tuple(history)
    beat=60/bpm
    groups=defaultdict(list)
    notes=tuple(sorted((n for n in history if 0<=n.start<seconds),key=lambda n:(n.start,n.program,n.pitch)))
    selected=set(n for n in notes if n.locked)
    for n in notes:
        if not n.locked:groups[n.program].append(n)
    # Per-beat harmonic outer voices and actual attacks; favor sustained
    # notes and metrical accents over repeated ornamental fragments.
    cells=defaultdict(list)
    for n in notes:
        if not n.locked and n.program!=128:cells[int(n.start/beat)].append(n)
    def salience(n):
        pos=n.start/beat
        return min(2.,n.duration/beat)*1.8-.8*abs(pos-round(pos))+.12*n.velocity/127
    for cell in cells.values():
        selected.add(min(cell,key=lambda n:(n.pitch,-salience(n))))
        selected.add(max(cell,key=lambda n:(n.pitch,salience(n))))
    # Preserve each active instrument's phrase endpoints and best attack
    # in each half-beat (beat for sparse intentions). This is a context
    # representation, not an output note budget.
    step=beat*(.5 if density>=.45 else 1.)
    for p,voice in groups.items():
        if p==128:continue
        selected.update((voice[0],voice[-1]))
        buckets=defaultdict(list)
        for n in voice:buckets[int(n.start/step)].append(n)
        for cell in buckets.values():selected.add(max(cell,key=salience))
    return tuple(n for n in notes if n in selected)

def context_stats(notes):
    counts=Counter(str(n.program) for n in notes)
    return dict(notes=len(notes),programs=dict(counts),locked=sum(n.locked for n in notes))

def role_targets(programs):
    """Soft target shares, not quotas; lead/bass/support then colors."""
    weights=[1.25,1.0,1.1]+[.65]*max(0,len(programs)-3)
    total=sum(weights[:len(programs)])
    return {p:w/total for p,w in zip(programs,weights)} if total else {}

def balance_bias(counts,targets,strength):
    """Log-ratio feedback with smoothing, bounded; no program is masked."""
    total=sum(counts.get(p,0) for p in targets)
    if not targets or strength<=0:return {}
    prior=6.
    return {p:max(-4.,min(4.,strength*math.log((total+prior)*share/(counts.get(p,0)+prior*share))))
            for p,share in targets.items()}
