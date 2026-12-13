"""Live scheduling guard based on observed control-loop jitter.

Never stretch musical phrases or lower note density to hide a missed deadline.
"""
from collections import deque
import math

class LiveBudget:
    def __init__(self):
        self.gaps=deque(maxlen=120)
        self.previous=None
        self.inference=deque(maxlen=24)
        self.control_submit=deque(maxlen=2048)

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

    def reset_inference(self):
        self.inference.clear()

    def observe_inference(self,worker_seconds,phrase_seconds,success):
        if not success or not math.isfinite(worker_seconds) or not math.isfinite(phrase_seconds) or worker_seconds<=0 or phrase_seconds<=0:
            self.reset_inference()
            return
        self.inference.append((worker_seconds,worker_seconds/phrase_seconds))

    def request_lead(self,phrase_seconds,lookahead,*,floor=.65,warmup=8,min_seconds=1.):
        """Conservative late binding after measured warmup. Never relax deadlines.
        A failed generation clears the estimate and restores eager submission.
        None means submit eagerly; estimates are valid only in this session."""
        if not .25<=floor<=1.:raise ValueError('invalid reserve floor')
        if not 1<=warmup<=24 or not .35<=min_seconds<=2.:raise ValueError('invalid responsive reserve')
        if len(self.inference)<warmup:return None
        ratios=sorted(x[1] for x in self.inference)
        p95=ratios[math.ceil(.95*len(ratios))-1]
        reserve=max(min_seconds,floor*phrase_seconds,1.5*p95*phrase_seconds,
                    1.1*max(x[0] for x in self.inference))
        return lookahead+reserve+.12

    def observe_control_submit(self,seconds):
        if math.isfinite(seconds) and seconds>=0:self.control_submit.append(seconds*1000)

    def control_telemetry(self):
        a=sorted(self.control_submit)
        return dict(samples=len(a),median_ms=a[len(a)//2] if a else None,p95_ms=a[math.ceil(.95*len(a))-1] if a else None)

    def telemetry(self):
        return dict(frame_samples=len(self.gaps),frame_p95_ms=1000*self.p95_gap,
                    fps=len(self.gaps)/sum(self.gaps) if self.gaps else None)
