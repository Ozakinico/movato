"""Fast performer control at actual note dispatch, independent of AI generation.

The model owns pitch classes, attacks and nominal durations. The performer owns
dynamics, articulation and role balance. No new notes, no sampling on audio thread.
"""
from dataclasses import dataclass
from collections import deque
import math

def clamp(x,lo=0.,hi=1.):
    return max(lo,min(hi,x))

@dataclass(frozen=True)
class Touch:
    energy: float=.5
    register: float=.5
    density: float=.5
    articulation: float=.2

def from_motion(intent,features):
    if features is None:
        return None
    # Faster than the phrase-intent follower; all values are body-relative.
    speed=clamp(features.speed/2.4)
    spread=features.spread
    energy=clamp(.06+.52*spread+.52*speed) if spread is not None else clamp(.12+.80*speed)
    articulation=clamp(.05+1.10*features.sharpness+.25*speed)
    return Touch(energy,clamp(features.height),clamp(intent.density),articulation)

class TouchEngine:
    def __init__(self,programs):
        self.programs=tuple(programs)
        self.reset()

    def reset(self):
        self.state=Touch()
        self.target=None
        self.observed=None
        self.accent=0.
        self.accent_at=None
        self.last=None
        self.cc={}
        self.updates=0
        self.stroke_count=0
        self.attacks=0
        self.gated=0
        self.max_control_age=0.
        self.pending_observation=None
        self.control_delays=deque(maxlen=2048)
        self.max_stroke_age=0.
        self.min_cc=127
        self.max_cc=0

    def update(self,observed,state):
        self.observed=observed
        self.target=state
        if state is not None:
            self.updates+=1
            self.pending_observation=observed

    def stroke(self,observed,strength):
        if self.target is None:return
        self.accent=max(self.accent,clamp(strength))
        self.accent_at=observed
        self.stroke_count+=1

    def step(self,now,dt):
        # Stale tracking returns gently to neutral rather than freezing a loud note.
        if self.target is None or self.observed is None or now-self.observed>.35:
            target=Touch()
        else:target=self.target
        alpha=1-math.exp(-max(0.,dt)/.075)
        self.state=Touch(*(a+(b-a)*alpha for a,b in zip(vars(self.state).values(),vars(target).values())))
        if self.pending_observation is not None:
            self.control_delays.append(max(0.,now-self.pending_observation)*1000)
            self.pending_observation=None
        if self.accent_at is not None:
            self.max_stroke_age=max(self.max_stroke_age,max(0.,now-self.accent_at))
            self.accent_at=None
        self.accent*=math.exp(-max(0.,dt)/.20)
        self.last=now
        e,r,d=self.state.energy,self.state.register,self.state.density
        # Height changes the foreground balance without pitch jumps or new notes.
        # Density affects the supporting voice's prominence, not hidden note deletion.
        base=38+78*e+24*self.accent
        out={}
        for i,p in enumerate(self.programs):
            role=(-12+24*r) if i==0 else (12-24*r) if i==1 else (-12+24*d)
            value=round(clamp(base+role,24,127))
            if self.cc.get(p)!=value:
                self.cc[p]=value
                out[p]=value
                self.min_cc=min(self.min_cc,value);self.max_cc=max(self.max_cc,value)
        return out

    def attack(self,program,velocity,duration,now):
        if program not in self.programs or self.target is None or self.observed is None or now-self.observed>.35:
            return velocity,duration
        self.attacks+=1
        self.max_control_age=max(self.max_control_age,max(0.,now-self.observed))
        e,a=self.state.energy,self.state.articulation
        v=round(clamp(velocity*(.66+.65*e+.18*self.accent),1,127))
        # Shortening only. Preserve every learned attack and never lengthen into a collision.
        strength=1. if program==self.programs[0] else .65
        ratio=1.-.70*strength*clamp((a-.18)/.82)
        length=min(duration,max(.045,duration*ratio))
        self.gated+=int(length<duration-1e-6)
        return v,length

    def diagnostics(self):
        delays=sorted(self.control_delays)
        return dict(control_updates=self.updates,stroke_count=self.stroke_count,
                    control_to_callback_samples=len(delays),
                    control_to_callback_median_ms=delays[len(delays)//2] if delays else None,
                    control_to_callback_p95_ms=delays[math.ceil(.95*len(delays))-1] if delays else None,
                    adapted_attacks=self.attacks,shortened_attacks=self.gated,
                    max_control_age_ms=1000*self.max_control_age if self.attacks else None,
                    max_stroke_dispatch_age_ms=1000*self.max_stroke_age if self.stroke_count else None,
                    cc11_range=[self.min_cc,self.max_cc] if self.cc else None)
