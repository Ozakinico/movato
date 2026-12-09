"""Session lifecycle independent of camera, clock and native audio.
All callbacks execute on the control thread; audio commands are ordered.
"""
from dataclasses import replace
import math
from playing import plan_playing
from transport import PauseShift

class Session:
    def __init__(self,controller,planner,director,expression,ending,audio,patches,emit=lambda _:None):
        self.controller=controller
        self.planner=planner
        self.director=director
        self.expression=expression
        self.ending=ending
        self.audio=audio
        self.patches=patches
        self.emit=emit
        self.end_started=None
        self.tail_until=None
        self.rearm_block=False
        self.landing=None
        self.landing_notes=()
        self.prior=None
        self.held_at=None
        self.hold_owner=None

    @property
    def held(self):
        return self.held_at is not None

    def hold(self,now,owner="keyboard"):
        p=self.planner
        if self.held or self.controller.state!="PERFORMING" or p.current is None:
            return False
        anchor=now+.065
        if p.boundary is None or anchor>=p.boundary:
            return False
        p.advance(now,self.director)
        p.pause()
        self.held_at=anchor
        self.hold_owner=owner
        self.audio.hold(anchor)
        self.controller.tempo_assist.reset()
        self.emit({"fermata":"hold","time":now,"anchor":anchor})
        return True

    def unhold(self,now):
        if not self.held: return False
        delay=max(0.,now+.065-self.held_at)
        self.audio.unhold(delay)
        self.planner.unpause(PauseShift(self.held_at,delay))
        self.held_at=self.hold_owner=None
        self.controller.tempo_assist.reset()
        self.emit({"fermata":"resume","time":now,"delay":delay})
        return True

    def prepare(self,now):
        if self.controller.state!="PERFORMING":
            return False
        self.unhold(now)
        p=self.planner
        p.advance(now,self.director)
        self.prior=p.active_at(now)
        beat=60/(self.prior.intent.bpm if self.prior else self.controller.intent.bpm)
        origin=self.prior.origin if self.prior else now
        grid=p.beat_grid()
        self.landing=next((t for t in grid if t>=now+.025),origin+max(0,math.ceil((now+.025-origin)/beat))*beat)
        # Only material before landing informs the cadence. Do not learn future notes.
        material=p.material_until(self.landing,self.prior)
        self.landing_notes=tuple(plan_playing(self.director.close_notes(
            self.controller.intent,material=material),self.controller.intent,self.patches))
        self.audio.transition(self.landing)
        for item in self.landing_notes:
            self.audio.schedule(self.landing,item.note,item.style)
        p.invalidate()
        self.end_started=now
        self.controller.state="ENDING"
        self.emit({"ending":"prepare","time":now,"landing":self.landing})
        return True

    def cutoff(self,now):
        if self.controller.state not in ("ENDING","PERFORMING"):
            return False
        self.audio.release()
        self.held_at=self.hold_owner=None
        self.planner.invalidate()
        self.end_started=None
        self.tail_until=now+1.5
        self.rearm_block=True
        self.controller.state="RELEASING"
        self.ending.reset()
        self.emit({"ending":"cutoff","time":now})
        return True

    def cancel(self,now):
        if self.controller.state!="ENDING":
            return False
        p=self.planner
        # Preserve only material which had time to play, including any landing.
        # The queued next phrase may have been cancelled by the transition.
        # Never commit its notes; only the phrase actually selected at preparation.
        if self.prior is not None:
            p.commit_until(min(now,self.landing),self.director,self.prior)
        if self.landing_notes and now>self.landing:
            duration=now-self.landing
            notes=tuple(replace(x.note,duration=min(x.note.duration,duration-x.note.start))
                for x in self.landing_notes if x.note.start<duration)
            if notes:
                self.director.observe(notes,self.controller.intent,bars=0)
                prior_end=self.landing-p.history_origin
                old=tuple(n for n in p.history if n.start<prior_end)
                p.history=old+tuple(replace(n,start=n.start+prior_end) for n in notes)
                p.history_seconds=prior_end+min(duration,max(n.end for n in notes))
        self.audio.release()
        p.resume(now+.10)
        self.controller.state="PERFORMING"
        self.end_started=None
        self.ending.reset()
        self.emit({"ending":"cancel","time":now})
        return True

    def reset(self,block=True):
        self.audio.reset()
        self.planner.reset()
        self.controller.reset()
        self.director.reset()
        self.expression.reset()
        self.ending.reset()
        self.end_started=self.tail_until=self.landing=self.prior=None
        self.held_at=self.hold_owner=None
        self.landing_notes=()
        self.rearm_block=block

    def tick(self,now,gestures=()):
        if "prepare" in gestures: self.prepare(now)
        if "cutoff" in gestures: self.cutoff(now)
        if "cancel" in gestures or (self.end_started is not None and now-self.end_started>3.5):
            self.cancel(now)
        if self.tail_until is not None and now>=self.tail_until:
            self.reset()
