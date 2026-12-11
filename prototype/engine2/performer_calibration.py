"""Optional, local-only movement range fitting for the embodied instrument.
Never learn from tracking loss or silently change sensitivity during a take.
"""
from dataclasses import dataclass,replace
import math

def quantile(values,q):
    a=sorted(values)
    i=(len(a)-1)*q
    lo=int(i);hi=min(lo+1,len(a)-1)
    return a[lo]+(a[hi]-a[lo])*(i-lo)

@dataclass(frozen=True)
class Axis:
    low: float
    high: float
    def map(self,value):
        return max(0.,min(1.,(value-self.low)/(self.high-self.low)))

@dataclass(frozen=True)
class RangeProfile:
    spread: Axis|None=None
    height: Axis|None=None
    speed: Axis|None=None
    def apply(self,features):
        if features is None:return None
        return replace(features,
            spread=self.spread.map(features.spread) if self.spread and features.spread is not None else features.spread,
            height=self.height.map(features.height) if self.height else features.height,
            speed=2.4*self.speed.map(features.speed) if self.speed else features.speed)
    @property
    def axes(self):
        return tuple(name for name in ('spread','height','speed') if getattr(self,name) is not None)

class PerformanceCalibration:
    PHASES=(
        ('compact','胸の前で小さく、ゆっくり動く','Small and slow movements at chest height'),
        ('wide','腕を左右に広げ、ゆっくり戻す','Open your arms wide, then return'),
        ('height','両手を低い位置から顔の高さまで動かす','Move your hands from low to high'),
        ('speed','無理のない範囲で、速い動きと遅い動きを試す','Try faster and slower movements comfortably'),
    )
    def __init__(self,phase_seconds=2.5):
        self.phase_seconds=phase_seconds
        self.started=None
        self.rows=[]
    @property
    def active(self):return self.started is not None
    def begin(self,now):
        self.started=now
        self.rows=[[] for _ in self.PHASES]
    def cancel(self):
        self.started=None;self.rows=[]
    def phase(self,now):
        return min(len(self.PHASES)-1,max(0,int((now-self.started)/self.phase_seconds)))
    def prompt(self,now,ja):
        if not self.active:return None
        i=self.phase(now)
        return (f'{i+1}/{len(self.PHASES)}',self.PHASES[i][1 if ja else 2])
    def update(self,now,features,both_arms):
        if not self.active:return None
        elapsed=now-self.started
        if elapsed<len(self.PHASES)*self.phase_seconds:
            if features is not None and both_arms and elapsed>=0:
                i=self.phase(now)
                if elapsed-i*self.phase_seconds>=.3:
                    self.rows[i].append(features)
            return None
        rows=self.rows
        self.cancel()
        if any(len(group)<8 for group in rows):
            return RangeProfile()
        def fit(name,groups,minimum):
            vals=[getattr(f,name) for i in groups for f in rows[i]]
            vals=[v for v in vals if v is not None and math.isfinite(v)]
            if len(vals)<16:return None
            lo,hi=quantile(vals,.10),quantile(vals,.90)
            return Axis(lo,hi) if hi-lo>=minimum else None
        return RangeProfile(fit('spread',(0,1),.22),fit('height',(2,),.20),fit('speed',(0,3),.45))
