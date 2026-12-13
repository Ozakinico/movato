"""Deliberate right-hand pulse. Predict only one beat ahead from coherent evidence.
The stable score clock remains authoritative; silence and erratic gestures hold tempo.
"""
from statistics import median
import math

class PerformerPulse:
    def __init__(self,follow=False):
        self.follow=follow
        self.reset()

    def reset(self):
        self.last=None
        self.gaps=[]
        self.period=None
        self.confirmed_period=None
        self.confirmed_at=None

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
            self.confirmed_period=None;self.confirmed_at=None
            return True
        self.gaps=(self.gaps+[gap])[-4:]
        count=2 if self.follow else 3
        if len(self.gaps)<count:
            self.period=None
            return True
        recent=self.gaps[-count:]
        candidate=median(recent)
        tolerance=.15 if self.follow else .10
        self.period=candidate if max(abs(g-candidate) for g in recent)<=tolerance*candidate else None
        if self.period is not None:
            self.confirmed_period=self.period
            self.confirmed_at=t
        return True

    def prediction(self,now):
        if self.period is None or self.last is None or now-self.last>1.15*self.period:return None
        # Never extrapolate an unobserved series of beats.
        return self.last+self.period

    def target_bpm(self,now):
        if not self.follow:
            return 60/self.period if self.prediction(now) is not None else None
        if self.confirmed_period is None or self.last is None:return None
        # One irregular observation must not discard a recent coherent tempo.
        # Silence and multiple inconsistent observations expire the target.
        if now-self.last>1.75*self.confirmed_period or now-self.confirmed_at>max(2.,3*self.confirmed_period):return None
        return 60/self.confirmed_period

    def next_bpm(self,now,current):
        target=self.target_bpm(now)
        if target is None:return current
        target=max(43.,min(210.,target))
        if abs(target-current)<(1 if self.follow else 2):return current
        # Slew at the bar boundary; existing audio and generation deadlines never move.
        limit=(.12 if self.follow else .06)*current
        gain=.80 if self.follow else .55
        return round(max(43.,min(210.,current+max(-limit,min(limit,gain*(target-current))))))

    def status(self,now):
        p=self.prediction(now)
        return {'locked':p is not None,'estimated_bpm':round(60/self.period,1) if p is not None else None,
                'next_stroke':p,'target_bpm':self.target_bpm(now),
                'intervals':len(self.gaps),'required_intervals':2 if self.follow else 3}
