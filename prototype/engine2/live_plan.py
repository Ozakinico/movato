"""Clock-independent live phrase planning; no camera, model or audio imports."""
from dataclasses import dataclass,replace
from events import Event
from live_controls import Intent
from rhythm import merge_history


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
    target: float|None=None
    harmony: tuple=()
    strict_target: bool=False


@dataclass(frozen=True)
class Phrase:
    source: str
    origin: float
    seconds: float
    intent: Intent
    notes: tuple
    request: Request|None=None
    recall: tuple=()
    beats: tuple=()


class Planner:
    """Generate asynchronously and consume only on future phrase boundaries.
    A late result may be used at a later boundary, but not after reset or a major
    expression change. Never replace already scheduled/played user events.
    """
    def __init__(self,bars=1,*,continuous_intent=False,performer_touch=False):
        if bars not in (1,2,4):
            raise ValueError("bars must be 1, 2 or 4")
        self.bars=bars
        self.continuous_intent=continuous_intent
        self.performer_touch=performer_touch
        self.epoch=0
        self.reset()

    def reset(self):
        self.epoch+=1
        self.boundary=None
        self.current=None
        self.previous=None
        self.history=()
        self.history_seconds=0.
        self.history_origin=0.
        self.direct=[]
        self.quantized=set()
        self.pending=None
        self.ready=None
        self.sequence=0
        self.model_phrases=0
        self.fallback_phrases=0
        self.discarded=0
        self.last_complete_reason=None
        self.last_take_reason=None
        self.committed_origin=None
        self.committed_until=None
        self.paused=False

    def begin(self,origin):
        self.reset()
        self.boundary=origin

    def pause(self):
        self.paused=True
        self.epoch+=1
        self.pending=self.ready=None

    def unpause(self,warp):
        self.retime(warp)
        self.paused=False

    def invalidate(self):
        self.paused=False
        self.epoch+=1
        self.pending=self.ready=None
        self.boundary=None

    def resume(self,origin):
        self.invalidate()
        self.current=self.previous=None
        self.boundary=origin

    def active_at(self,now):
        if self.current is not None and now>=self.current.origin:
            return self.current
        return self.previous

    def material_until(self,now,phrase=None):
        p=phrase or self.active_at(now)
        if p is None:
            return self.history
        cutoff=max(0.,min(p.seconds,now-p.origin))
        notes=tuple(replace(n,duration=min(n.duration,cutoff-n.start))
            for n in p.notes if n.start<cutoff)
        direct=tuple(replace(n,start=n.start-p.origin,duration=min(n.duration,p.origin+cutoff-n.start))
            for n in self.direct if p.origin<=n.start<p.origin+cutoff)
        return merge_history(notes,direct) or self.history

    def commit_until(self,now,director,phrase=None):
        p=phrase or self.active_at(now)
        if p is None:
            return
        cutoff=max(0.,min(p.seconds,now-p.origin))
        if cutoff<=0 or self.committed_origin==p.origin:
            return
        notes=tuple(replace(n,duration=min(n.duration,cutoff-n.start))
            for n in p.notes if n.start<cutoff)
        direct=tuple(replace(n,start=n.start-p.origin,
            duration=min(n.duration,p.origin+cutoff-n.start))
            for n in self.direct if p.origin<=n.start<p.origin+cutoff)
        self.history=merge_history(notes,direct)
        self.history_seconds=cutoff
        self.history_origin=p.origin
        self.committed_origin=p.origin
        self.committed_until=cutoff
        self.direct=[n for n in self.direct if n.start>=p.origin+cutoff]
        self.quantized.intersection_update(self.direct)
        motif=p.recall or (p.request.theme if p.request else ())
        if motif and all(any(n.program==t.program and n.pitch==t.pitch for n in notes) for t in motif):
            director.returned()
        director.observe(self.history,p.intent,bars=cutoff/p.seconds*self.bars)

    def advance(self,now,director):
        if self.paused: return
        if self.previous is not None and now>=self.previous.origin+self.previous.seconds:
            self.commit_until(self.previous.origin+self.previous.seconds,director,self.previous)
            self.previous=None
        if self.current is not None and now>=self.current.origin+self.current.seconds:
            self.commit_until(self.current.origin+self.current.seconds,director,self.current)

    def beat_grid(self):
        return tuple(sorted(set(t for p in (self.previous,self.current) if p for t in p.beats)))

    def retime(self,warp):
        """Map pending symbolic phrase timestamps by the same warp as audio.
        Already elapsed material and direct inputs retain wall-clock times."""
        def update(p):
            if p is None or p.origin+p.seconds<=warp.anchor: return p
            origin=warp(p.origin)
            notes=tuple(replace(n,start=warp(p.origin+n.start)-origin,
                duration=warp(p.origin+n.end)-warp(p.origin+n.start))
                for n in p.notes)
            return replace(p,origin=origin,seconds=warp(p.origin+p.seconds)-origin,
                notes=notes,beats=tuple(warp(t) for t in p.beats))
        self.previous=update(self.previous)
        self.current=update(self.current)
        if self.boundary is not None: self.boundary=warp(self.boundary)
        # Quantized drum hits follow the same future beat warp; immediate melody does not.
        updated=[];quantized=set()
        for n in self.direct:
            if n in self.quantized:
                n=replace(n,start=warp(n.start),duration=warp(n.end)-warp(n.start))
                quantized.add(n)
            updated.append(n)
        self.direct=updated;self.quantized=quantized

    def duration(self,intent):
        return self.bars*240/intent.bpm

    def request(self,intent,*,forecast=False,now=None):
        if self.paused or self.boundary is None or self.pending is not None or self.ready is not None:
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
        if forecast and self.current is not None:
            # Explicit forecast of the already scheduled phrase, not committed
            # memory. Future direct notes are never invented. Reset/hold/end
            # invalidate the epoch; a shifted target discards the forecast.
            phrase=self.current
            if abs(phrase.origin+phrase.seconds-self.boundary)<.02:
                window=min(phrase.seconds,6.,max(0.,29.9-duration))
                cutoff=phrase.seconds-window
                forecast_notes=tuple(n for n in phrase.notes if not n.locked and n.program!=128)
                actual_direct=tuple(replace(n,start=n.start-phrase.origin) for n in self.direct if now is not None and phrase.origin<=n.start<min(now,self.boundary))
                context=[]
                for n in forecast_notes+actual_direct:
                    start=max(n.start,cutoff);end=min(n.end,phrase.seconds)
                    if end>start:context.append(replace(n,start=start-cutoff,duration=end-start))
                # A shorter generation window must not imply a shorter musical memory.
                # Only append previously committed, adjacent material; no invented future.
                if self.performer_touch and self.bars==1 and abs(self.history_origin+self.history_seconds-phrase.origin)<.12:
                    prior_window=min(self.history_seconds,max(0.,6.-window),max(0.,29.9-duration-window))
                    if prior_window>0:
                        prior_cutoff=self.history_seconds-prior_window
                        previous=[]
                        for n in self.history:
                            start=max(n.start,prior_cutoff);end=min(n.end,self.history_seconds)
                            if end>start:previous.append(replace(n,start=start-prior_cutoff,duration=end-start))
                        context=previous+[replace(n,start=n.start+prior_window) for n in context]
                        window+=prior_window
        req=Request(self.epoch,self.sequence,intent,duration,tuple(context),window,target=self.boundary,strict_target=forecast)
        self.pending=req
        return req

    def complete(self,req,notes):
        if req!=self.pending or req.epoch!=self.epoch:
            self.last_complete_reason='stale_request'
            return False
        self.pending=None
        if req.strict_target and (self.boundary is None or req.target is None or abs(self.boundary-req.target)>.12):
            self.discarded+=1
            self.last_complete_reason='target_shift'
            return False
        notes=tuple(n for n in notes if n.program!=128 and 0<=n.start<req.seconds)
        if not notes:
            self.last_complete_reason='empty_or_incomplete'
            return False
        self.last_complete_reason='ready'
        self.ready=(req,notes)
        return True

    def fail(self,req):
        if self.pending==req:
            self.pending=None

    def direct_hit(self,now,pitch,velocity,program=128,duration=.12,quantized=False):
        if self.boundary is not None or self.current is not None:
            n=Event(now,duration,pitch,program,velocity,True)
            if quantized:
                self.direct=[x for x in self.direct if not (x in self.quantized and x.pitch==pitch and abs(x.start-now)<.018)]
                self.quantized.add(n)
            self.direct.append(n)
            self.direct=self.direct[-256:]
            self.quantized.intersection_update(self.direct)

    def due(self,now,lookahead=.10):
        return not self.paused and self.boundary is not None and now+lookahead>=self.boundary

    def rejection_reason(self,req,intent):
        if req.epoch!=self.epoch:return 'epoch'
        if req.strict_target and req.target is not None:
            if self.boundary is None or abs(self.boundary-req.target)>.12:return 'target_shift'
        elif req.target is not None and (self.boundary is None or self.boundary-req.target>max(8.,2*req.seconds)):
            return 'stale_target'
        if not .7<=intent.bpm/req.intent.bpm<=1.43:return 'tempo'
        for field,limit in (('energy',.40),('register',.40),('articulation',.40),('tension',.40),
                            ('density',.40),('flow',.40),('presence',.45)):
            # In embodied mode these axes have a late rendering path, so a
            # sharp movement alone need not throw away a complete AI phrase.
            if self.performer_touch and req.strict_target and field in ('energy','register','articulation','flow','presence'):continue
            if abs(getattr(req.intent,field)-getattr(intent,field))>limit:return 'intent_'+field
        if req.intent.profile!=intent.profile and not (self.performer_touch and req.strict_target):
            # In live continuous mode, a minor threshold crossing is not a
            # discrete command. Large energy changes still reject stale music.
            if not (self.continuous_intent and req.strict_target and abs(req.intent.energy-intent.energy)<=.15):
                return 'profile'
        return None

    def take(self,now,intent,fallback,director=None,*,lookahead=.10):
        if not self.due(now,lookahead):
            return None
        if director is not None:
            self.advance(now,director)
        elif self.current is not None:
            self.history=self.current.notes
            self.history_seconds=self.current.seconds
            self.history_origin=self.current.origin
            self.direct=[n for n in self.direct if n.start>=self.history_origin]
        duration=self.duration(intent)
        # If stalled for an entire phrase, resume at now instead of flooding overdue audio.
        # Rebase after a missed phrase, rather than scheduling a burst of stale notes.
        origin=max(self.boundary,now) if now-self.boundary>duration else self.boundary
        chosen=None
        self.last_take_reason='not_ready'
        if self.ready is not None:
            req,notes=self.ready
            self.ready=None
            reason=self.rejection_reason(req,intent)
            self.last_take_reason=reason or 'model'
            if reason is None:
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
        if director is not None and self.current is not None and self.current.origin+self.current.seconds>now:
            self.previous=self.current
        chosen=replace(chosen,beats=tuple(origin+i*duration/(self.bars*4) for i in range(self.bars*4+1)))
        self.current=chosen
        self.boundary=origin+duration
        return chosen
