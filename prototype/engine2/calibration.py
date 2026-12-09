"""Explicit in-standby movement-range calibration. No camera frames stored."""
import math

class Calibration:
    def __init__(self):
        self.start=None
        self.samples=[]
    def begin(self,now):
        self.start=now; self.samples=[]
    @property
    def active(self): return self.start is not None
    def update(self,now,sample):
        if not self.active: return None
        if sample is not None and sample.left is not None and sample.right is not None:
            self.samples.append(max(math.hypot(*sample.left),math.hypot(*sample.right)))
        if now-self.start<3.: return None
        values=sorted(self.samples);self.start=None;self.samples=[]
        if len(values)<20: return (False,1.)
        reach=values[round(.9*(len(values)-1))]
        if reach<.45: return (False,1.)
        return (True,max(.5,min(2.,1.5/reach)))

def conduct_gate(left_visible,left_gate,was_conducting):
    # An occluded gate hand must not convert the next baton beat to a kick.
    return bool(left_gate) if left_visible else bool(was_conducting)
