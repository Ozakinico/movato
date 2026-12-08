"""Clock-independent live phrase planning; no camera, model or audio imports."""
from dataclasses import dataclass,replace
from events import Event
from live_controls import Intent


@dataclass(frozen=True)
class Request:
    epoch: int
    sequence: int
    intent: Intent
    seconds: float
    history: tuple
    history_seconds: float


@dataclass(frozen=True)
class Phrase:
    source: str
    origin: float
    seconds: float
    intent: Intent
    notes: tuple
    request: Request|None=None


class Planner:
    """Generate asynchronously and consume only on future phrase boundaries.
    A late result may be used at a later boundary, but not after reset or a major
    expression change. Never replace already scheduled/played user events.
    """
    def __init__(self,bars=1):
        if bars not in (1,2,4):
            raise ValueError("bars must be 1, 2 or 4")
        self.bars=bars
        self.epoch=0
        self.reset()

    def reset(self):
        self.epoch+=1
        self.boundary=None
        self.current=None
        self.history=()
        self.history_seconds=0.
        self.direct=[]
        self.pending=None
        self.ready=None
        self.sequence=0
        self.model_phrases=0
        self.fallback_phrases=0
        self.discarded=0

    def begin(self,origin):
        self.reset()
        self.boundary=origin

    def duration(self,intent):
        return self.bars*240/intent.bpm

    def request(self,intent):
        if self.boundary is None or self.pending is not None or self.ready is not None:
            return None
        self.sequence+=1
        req=Request(self.epoch,self.sequence,intent,self.duration(intent),self.history,self.history_seconds)
        self.pending=req
        return req

    def complete(self,req,notes):
        if req!=self.pending or req.epoch!=self.epoch:
            return False
        self.pending=None
        notes=tuple(n for n in notes if n.program!=128 and 0<=n.start<req.seconds)
        if not notes:
            return False
        self.ready=(req,notes)
        return True

    def fail(self,req):
        if self.pending==req:
            self.pending=None

    def direct_hit(self,now,pitch,velocity):
        if self.current is not None:
            offset=now-self.current.origin
            if 0<=offset<self.current.seconds:
                self.direct.append(Event(offset,min(.12,self.current.seconds-offset),pitch,128,velocity,True))

    def due(self,now,lookahead=.10):
        return self.boundary is not None and now+lookahead>=self.boundary

    def take(self,now,intent,fallback):
        if not self.due(now):
            return None
        if self.current is not None:
            self.history=self.current.notes+tuple(self.direct)
            self.history_seconds=self.current.seconds
            self.direct=[]
        duration=self.duration(intent)
        # If stalled for an entire phrase, resume at now instead of flooding overdue audio.
        origin=max(self.boundary,now) if now-self.boundary>duration else self.boundary
        chosen=None
        if self.ready is not None:
            req,notes=self.ready
            self.ready=None
            if (req.epoch==self.epoch and abs(req.intent.energy-intent.energy)<=.40
                and abs(req.intent.register-intent.register)<=.40
                and .7<=intent.bpm/req.intent.bpm<=1.43
                and req.intent.profile==intent.profile):
                ratio=duration/req.seconds
                chosen=Phrase("model",origin,duration,intent,tuple(
                    replace(n,start=n.start*ratio,duration=min(n.duration,req.seconds-n.start)*ratio)
                    for n in notes),req)
                self.model_phrases+=1
            else:
                self.discarded+=1
        if chosen is None:
            chosen=Phrase("fallback",origin,duration,intent,tuple(fallback(intent,self.bars)))
            self.fallback_phrases+=1
        self.current=chosen
        self.boundary=origin+duration
        return chosen
