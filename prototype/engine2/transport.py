"""Assist a conductor, rather than force a performer to follow a metronome.
One stable tempo target; uncertain taps never change it. Time is monotonic."""
from dataclasses import dataclass
from statistics import median
import math

@dataclass(frozen=True)
class Warp:
    anchor: float
    ratio: float
    def __call__(self,t):
        return t if t<=self.anchor else self.anchor+(t-self.anchor)*self.ratio

class TempoAssist:
    """Deadband, robust evidence, bounded slew and holdover.
    Taps express intent, never become an obligatory clock. A missed or doubled
    beat is ambiguous; favor the existing pulse instead of changing octaves.
    """
    def __init__(self,strength=.75):
        if not 0<=strength<=1: raise ValueError("assist must be 0–1")
        self.strength=strength
        self.reset()
    def reset(self):
        self.last=None
        self.gaps=[]
        self.status="holding"
    def state(self,now,bpm):
        if self.last is None or now-self.last>max(1.2,2.5*60/bpm):
            return "holding"
        return self.status
    def tap(self,now,bpm):
        period=60/bpm
        if not math.isfinite(now): return bpm
        if self.last is None or now-self.last>max(1.5,2.6*period):
            self.reset();self.last=now;self.status="listening"
            return bpm
        dt=now-self.last
        if dt<=0: return bpm
        # Ignore an early stray/double tap without shifting the reference.
        if dt<max(.22,.57*period): return bpm
        self.last=now
        if dt>1.395 or dt<.286 or dt>1.65*period:
            self.gaps=[];self.status="locked"
            return bpm
        self.gaps=(self.gaps+[dt])[-4:]
        dead=.025+.045*self.strength
        evidence=2 if self.strength<.9 else 3
        if len(self.gaps)<evidence:
            self.status="listening";return bpm
        gaps=self.gaps[-evidence:]
        offsets=[g/period-1 for g in gaps]
        # Consistent signed change, or repeated trend. Alternating errors
        # cannot pull the tempo back and forth.
        consistent=all(x>dead for x in offsets) or all(x<-dead for x in offsets)
        candidate=median(gaps)
        if not consistent or max(abs(g-candidate) for g in gaps)>(.11+.06*(1-self.strength))*candidate:
            self.status="locked";return bpm
        target=max(43.,min(210.,60/candidate))
        fraction=.80-.30*self.strength
        step=max(-.085*bpm,min(.085*bpm,(target-bpm)*fraction))
        # Once close enough to an intentional new target, settle instead of oscillating.
        new=max(43.,min(210.,bpm+step))
        self.status="following"
        return new

class ConductorClock:
    """The sole tempo target comes from TempoAssist in Controller.
    Adjust only future generated timing; preserve all committed input.
    Small phase deviations are absorbed, not repeatedly integrated as tempo.
    """
    def __init__(self):
        self.reset()
    def reset(self):
        self.assist=TempoAssist()
        self.period=None
        self.error=0.
        self.target=None
    def tap(self,now,grid,bpm=None):
        grid=tuple(sorted(set(grid)))
        if len(grid)<2: return None
        nearest=min(grid,key=lambda t:abs(t-now))
        nominal=grid[-1]-grid[-2]
        if nominal<=0:return None
        # Standalone compatibility for isolated simulations. Live always passes
        # the controller's single target, so there is no competing estimator.
        if bpm is None:
            old=self.target if self.target is not None else 60/nominal
            bpm=self.assist.tap(now,old)
        old=self.target
        self.target=bpm
        self.period=60/bpm
        self.error=now-nearest
        anchor=now+.065
        if anchor>=grid[-1]: return None
        ratio=max(.88,min(1.14,self.period/nominal))
        # Match target only; never alter a locked tempo in pursuit of noisy phase.
        if abs(ratio-1)<.012:return None
        return Warp(anchor,ratio)


@dataclass(frozen=True)
class PauseShift:
    anchor: float
    delay: float
    def __call__(self,t):
        return t if t<=self.anchor else t+self.delay

class FermataGesture:
    """Optional deliberate left pinch with open right hand.
    Tracking loss is not release. A visible opening is required."""
    def __init__(self):
        self.reset()
    def reset(self):
        self.since=None
        self.release_since=None
        self.active=False
    def update(self,now,left_pinch,right_open,level=True):
        if left_pinch is None or right_open is None:
            self.since=self.release_since=None
            return None
        if self.active:
            if left_pinch<.45:
                if self.release_since is None: self.release_since=now
                if now-self.release_since>=.18:
                    self.reset()
                    return "resume"
            else: self.release_since=None
            return None
        if level and left_pinch>.80 and right_open>.72:
            if self.since is None: self.since=now
            if now-self.since>=.45:
                self.active=True
                return "hold"
        else:
            self.since=None
        return None
