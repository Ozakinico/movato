"""Conductor phase/tempo tracking in monotonic time.
Never move already committed sound or direct human notes. No implicit stops.
"""
from dataclasses import dataclass
from statistics import median
import math

@dataclass(frozen=True)
class Warp:
    anchor: float
    ratio: float
    def __call__(self,t):
        return t if t<=self.anchor else self.anchor+(t-self.anchor)*self.ratio

class ConductorClock:
    def __init__(self):
        self.reset()
    def reset(self):
        self.last=None
        self.intervals=[]
        self.period=None
        self.error=0.
    def tap(self,now,grid):
        """Phase lock to nearest beat only after two plausible intervals.
        Bounded correction of the uncommitted future, not a jump to a new phase."""
        grid=tuple(sorted(set(grid)))
        if len(grid)<2:
            self.reset()
            return None
        local=min(range(len(grid)),key=lambda i:abs(grid[i]-now))
        nominal=grid[min(local+1,len(grid)-1)]-grid[max(0,local-1)]
        nominal/=2 if 0<local<len(grid)-1 else 1
        if nominal<=0: return None
        if self.last is None or now-self.last>1.5:
            self.reset(); self.last=now
            return None
        gap=now-self.last
        if gap<.286: return None
        self.last=now
        if gap>1.395 or not .60*nominal<=gap<=1.60*nominal:
            self.intervals=[]; self.period=None
            return None
        self.intervals=(self.intervals+[gap])[-3:]
        if len(self.intervals)<2: return None
        period=median(self.intervals)
        if max(abs(x-period) for x in self.intervals)>.26*period:
            return None
        self.period=period if self.period is None else .55*self.period+.45*period
        self.error=now-grid[local]
        anchor=now+.065
        # A phase error is a small, reversible correction of future beat spacing.
        target=self.period+.22*self.error
        ratio=max(.88,min(1.14,target/nominal))
        return Warp(anchor,ratio) if abs(ratio-1)>.015 else None
