"""Live scheduling guard based on observed control-loop jitter.

Never stretch musical phrases or lower note density to hide a missed deadline.
"""
from collections import deque
import math

class LiveBudget:
    def __init__(self):
        self.gaps=deque(maxlen=120)
        self.previous=None

    def observe(self,now):
        if self.previous is not None:
            gap=now-self.previous
            if 0<gap<2.:self.gaps.append(gap)
        self.previous=now

    @property
    def p95_gap(self):
        if not self.gaps:return 0.
        return sorted(self.gaps)[math.ceil(.95*len(self.gaps))-1]

    def lookahead(self,audio_lead):
        # Two control-loop iterations plus a small scheduling safety margin.
        # Never reserve less than the existing .24s minimum.
        return min(.60,max(.24,audio_lead+.12,audio_lead+2*self.p95_gap+.03))

    def telemetry(self):
        return dict(frame_samples=len(self.gaps),frame_p95_ms=1000*self.p95_gap,
                    fps=len(self.gaps)/sum(self.gaps) if self.gaps else None)
