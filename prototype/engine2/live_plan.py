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
    theme: tuple=()
    tonal: tuple|None=None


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
        self.history_origin=0.
        self.direct=[]
        self.pending=None
        self.ready=None
        self.sequence=0
        self.model_phrases=0
        self.fallback_phrases=0
        self.discarded=0
        self.committed_origin=None
        self.committed_until=None

    def begin(self,origin):
        self.reset()
        self.boundary=origin

    def invalidate(self):
        self.epoch+=1
        self.pending=self.ready=None
        self.boundary=None

    def resume(self,origin):
        self.invalidate()
        self.current=None
        self.boundary=origin

    def material_until(self,now):
        if self.current is None:
            return self.history
        p=self.current
        cutoff=max(0.,min(p.seconds,now-p.origin))
        notes=tuple(replace(n,duration=min(n.duration,cutoff-n.start))
            for n in p.notes if n.start<cutoff)
        return notes or self.history

    def commit_until(self,now,director):
        if self.current is None:
            return
        p=self.current
        cutoff=max(0.,min(p.seconds,now-p.origin))
        if cutoff<=0 or self.committed_origin==p.origin:
            return
        notes=tuple(replace(n,duration=min(n.duration,cutoff-n.start))
            for n in p.notes if n.start<cutoff)
        direct=tuple(replace(n,start=n.start-p.origin,
            duration=min(n.duration,p.origin+cutoff-n.start))
            for n in self.direct if p.origin<=n.start<p.origin+cutoff)
        self.history=notes+direct
        self.history_seconds=cutoff
        self.history_origin=p.origin
        self.committed_origin=p.origin
        self.committed_until=cutoff
        self.direct=[n for n in self.direct if n.start>=p.origin+cutoff]
        if p.request and p.request.theme and any(
            n.program==t.program and n.pitch==t.pitch for n in notes for t in p.request.theme):
            director.returned()
        director.observe(self.history,p.intent,bars=cutoff/p.seconds*self.bars)

    def duration(self,intent):
        return self.bars*240/intent.bpm

    def request(self,intent):
        if self.boundary is None or self.pending is not None or self.ready is not None:
            return None
        self.sequence+=1
        duration=self.duration(intent)
        # Keep at most six seconds of recent played context; rebase times.
        window=min(self.history_seconds,6.,max(0.,29.9-duration))
        cutoff=self.history_seconds-window
        direct=[replace(n,start=n.start-self.history_origin) for n in self.direct
                if self.history_origin<=n.start<self.history_origin+self.history_seconds]
        context=[]
        for n in self.history+tuple(direct):
            start=max(n.start,cutoff)
            end=min(n.end,self.history_seconds)
            if end>start:
                context.append(replace(n,start=start-cutoff,duration=end-start))
        req=Request(self.epoch,self.sequence,intent,duration,tuple(context),window)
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

    def direct_hit(self,now,pitch,velocity,program=128,duration=.12):
        if self.current is not None:
            self.direct.append(Event(now,duration,pitch,program,velocity,True))
            self.direct=self.direct[-256:]

    def due(self,now,lookahead=.10):
        return self.boundary is not None and now+lookahead>=self.boundary

    def take(self,now,intent,fallback,director=None):
        if not self.due(now):
            return None
        if director is not None:
            self.commit_until(now,director)
        elif self.current is not None:
            self.history=self.current.notes
            self.history_seconds=self.current.seconds
            self.history_origin=self.current.origin
            self.direct=[n for n in self.direct if n.start>=self.history_origin]
        duration=self.duration(intent)
        # If stalled for an entire phrase, resume at now instead of flooding overdue audio.
        origin=max(self.boundary,now) if now-self.boundary>duration else self.boundary
        chosen=None
        if self.ready is not None:
            req,notes=self.ready
            self.ready=None
            if (req.epoch==self.epoch and self.sequence-req.sequence<=1 and abs(req.intent.energy-intent.energy)<=.40
                and abs(req.intent.register-intent.register)<=.40
                and .7<=intent.bpm/req.intent.bpm<=1.43
                and abs(req.intent.articulation-intent.articulation)<=.40
                and abs(req.intent.tension-intent.tension)<=.40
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
