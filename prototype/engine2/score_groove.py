"""Deterministic performance map over an immutable written score.

Swing is a shared monotone beat subdivision warp. Role offsets and velocity
are bounded and applied after composition. Locked material is untouched.
"""
from dataclasses import dataclass
import math
from score_core import PPQ,sounding,sounding_end

@dataclass(frozen=True)
class Groove:
    swing:float=.0
    push:float=.0
    accent:float=.5
    levels:tuple=()
    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.swing,self.push,self.accent,*self.levels)):
            raise ValueError('nonfinite groove')
        if not 0<=self.swing<=.18 or not -1<=self.push<=1 or not 0<=self.accent<=1 or any(not 0<=x<=1 for x in self.levels):
            raise ValueError('groove outside bounds')

def warped(tick,g):
    whole,sub=divmod(tick,PPQ)
    midpoint=.5+g.swing;x=sub/PPQ
    y=x*2*midpoint if x<=.5 else midpoint+(x-.5)*2*(1-midpoint)
    return whole*PPQ+round(y*PPQ)

def level_at(g,bar):
    return g.levels[min(bar,len(g.levels)-1)] if g.levels else .5

def performance(voice,score,g=None,expressive=True):
    attacks=list(sounding(voice))
    starts=[]
    for first,end,last in attacks:
        t=first.start
        if g is not None and expressive and not first.locked:
            t=warped(t,g)
            # Stable role placement, not random independent jitter. Anchor all
            # downbeats and other bar boundaries to the common clock.
            if first.start%score.meter.ticks:
                role=first.role
                offset=round(g.push*12*(1 if voice.name.startswith('lead') or voice.name=='melody' else -.45 if role=='bass' else .25))
                t+=offset
            t=max(first.start//score.meter.ticks*score.meter.ticks,min(t,end-1))
        if starts:
            old,_,oldlast=attacks[len(starts)-1]
            t=max(t,starts[-1]+1)
            if old.locked:t=max(t,sounding_end(oldlast,expressive))
        starts.append(t)
    out=[]
    for i,(first,end,last) in enumerate(attacks):
        start=starts[i];off=sounding_end(last,expressive);vel=first.velocity
        if g is not None and expressive and not first.locked:
            off=warped(off,g)+(start-warped(first.start,g))
            # Keep an attack's written extent except for explicit tied notes.
            off=min(off,end)
            bar=first.start//score.meter.ticks
            local=first.start%score.meter.ticks
            accent=score.meter.weight(local)-2
            vel=round(vel+g.accent*(accent*3+((level_at(g,bar)-.5)*15)))
            vel=max(1,min(127,vel))
        if i+1<len(starts) and not first.locked:off=min(off,starts[i+1])
        if first.locked:start=first.start;off=sounding_end(last,expressive);vel=first.velocity
        out.append((first,start,max(start+1,off),vel))
    return tuple(out)

def expression_cc(score,voice,g):
    if g is None:return ()
    # Phrase/section-scale dynamics. MIDI CC11 is optional performance data,
    # separate from written note durations. Do not alter locked voices.
    if any(s.locked for s in voice.symbols):return ()
    values=[]
    for bar in range(score.bars):
        a=level_at(g,bar);b=level_at(g,min(score.bars-1,bar+1))
        for beat in range(score.meter.numerator):
            x=beat/score.meter.numerator
            val=round(83+30*(a+(b-a)*x)+4*math.sin(math.pi*x))
            values.append((bar*score.meter.ticks+beat*PPQ,11,max(1,min(127,val))))
    return tuple(values)
