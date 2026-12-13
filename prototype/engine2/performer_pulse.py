"""Deliberate right-hand pulse. Predict only one beat ahead from coherent evidence.
The stable score clock remains authoritative; silence and erratic gestures hold tempo.
"""
from statistics import median
import math

class PerformerPulse:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last=None
        self.gaps=[]
        self.period=None

    def tap(self,t,bpm):
        if not math.isfinite(t) or not 43<=bpm<=210:return False
        if self.last is None:
            self.last=t
            return True
        gap=t-self.last
        if gap<max(.20,.48*60/bpm):return False
        self.last=t
        # Do not interpret a missed beat as half tempo or a double tap as double tempo.
        reference=self.period or 60/bpm
        if not .286<=gap<=1.395 or not .55*reference<=gap<=1.60*reference:
            self.gaps=[];self.period=None
            return True
        self.gaps=(self.gaps+[gap])[-4:]
        if len(self.gaps)<3:
            self.period=None
            return True
        candidate=median(self.gaps[-3:])
        self.period=candidate if max(abs(g-candidate) for g in self.gaps[-3:])<=.10*candidate else None
        return True

    def prediction(self,now):
        if self.period is None or self.last is None or now-self.last>1.15*self.period:return None
        # Never extrapolate an unobserved series of beats.
        return self.last+self.period

    def next_bpm(self,now,current):
        if self.prediction(now) is None:return current
        target=max(43.,min(210.,60/self.period))
        if abs(target-current)<2:return current
        # Slew at the bar boundary; existing audio and generation deadlines never move.
        return round(max(43.,min(210.,current+max(-.06*current,min(.06*current,.55*(target-current))))))

    def status(self,now):
        p=self.prediction(now)
        return {'locked':p is not None,'estimated_bpm':round(60/self.period,1) if p is not None else None,
                'next_stroke':p}
