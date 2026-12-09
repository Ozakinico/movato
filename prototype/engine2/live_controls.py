"""Hardware-independent gesture interpretation. Phase 1/4 experimental mappings."""
from dataclasses import dataclass,replace
from statistics import median
import math
from transport import TempoAssist


def clamp(x,lo=0.,hi=1.):
    return min(hi,max(lo,x))


@dataclass(frozen=True)
class Intent:
    bpm: int=108
    energy: float=.45
    register: float=.5
    swing: float=0.
    articulation: float=.5
    tension: float=.5
    density: float=.5
    flow: float=.5
    presence: float=.5

    @property
    def profile(self):
        return "calm" if self.energy<.32 else "drive" if self.energy>.72 else "balanced"


class Controller:
    """A deliberate ready posture precedes either four taps or a conductor downbeat.
    Role gate: sustained raised/outward left hand selects conducting temporarily.
    Otherwise strikes are direct drums. These mappings are research hypotheses.
    """
    def __init__(self,bpm=108.,tempo_assist=.75,tempo_dynamic=False,allow_left_cue=True):
        self.tempo_dynamic=tempo_dynamic
        self.allow_left_cue=allow_left_cue
        self.tempo_assist=TempoAssist(tempo_assist)
        self.default_bpm=round(clamp(bpm,43.,210.))
        self.reset()

    def reset(self):
        self.tempo_assist.reset()
        self.state="STANDBY"
        self.intent=Intent(self.default_bpm)
        self.ready_since=None
        self.armed_at=None
        self.taps=[]
        self.deadline=None
        self.beats=[]
        self.conduct_since=None
        self.conducting=False
        self.lost_since=None
        self.last_motion=None
        self.mode="auto"

    def arm(self,now):
        if self.state=="STANDBY":
            self.state="ARMED"
            self.armed_at=now

    def set_mode(self,mode):
        if mode not in ("auto","conduct","drums","melody"):
            raise ValueError("invalid mode")
        if mode!=self.mode: self.tempo_assist.reset()
        self.mode=mode

    def update(self,now,tracked,ready=False,spread=None,height=None,gate=False):
        if self.state in ("ENDING","RELEASING"):
            return
        if not tracked:
            if self.lost_since is None:
                self.lost_since=now
            if self.state=="STANDBY":
                self.ready_since=None
            # Preserve explicit preparation and count through tracking gaps.
            # A long idle session can be cancelled with R; no hidden count reset.
            self.conducting=False
            self.conduct_since=None
            self.last_motion=None
            self.beats.clear()
            self.tempo_assist.reset()
            return
        self.lost_since=None
        if self.state=="STANDBY":
            if not ready:
                self.ready_since=None
            elif self.ready_since is None:
                self.ready_since=now
            elif now-self.ready_since>=.25:
                self.arm(now)
        # ARMED and COUNT_IN are latched until completion or explicit reset.
        if self.state=="PERFORMING":
            if gate:
                if self.conduct_since is None:
                    self.conduct_since=now
                self.conducting=now-self.conduct_since>=.35
            else:
                self.conduct_since=None
                self.conducting=False
                self.beats.clear()
                if self.mode!='conduct': self.tempo_assist.reset()
            dt=.033 if self.last_motion is None else clamp(now-self.last_motion,0.,.2)
            alpha=1-math.exp(-dt/.32)
            self.last_motion=now
            v=self.intent
            self.intent=replace(v,energy=v.energy+(clamp(spread)-v.energy)*alpha if spread is not None else v.energy,
                register=v.register+(clamp(height)-v.register)*alpha if height is not None else v.register)

    def cue(self,now,hand="right"):
        if self.state not in ("ARMED","COUNT_IN"):
            return False
        if hand=="left" and self.state=="ARMED" and self.allow_left_cue:
            # A deliberate preparation + left downstroke. Default tempo is explicit,
            # not guessed from a single motion. Four right taps remain alternative.
            self.deadline=now
            self.state="SCHEDULED"
            return True
        if hand!="right":
            return False
        if self.taps and now-self.taps[-1]<.286:
            return False
        self.taps.append(now)
        self.state="COUNT_IN"
        if len(self.taps)==4:
            gaps=[b-a for a,b in zip(self.taps,self.taps[1:])]
            # A missed recognition or pause is not a reason to erase progress.
            valid=[g for g in gaps if .286<=g<=1.395]
            period=median(valid) if valid else 60/self.intent.bpm
            # Median absorbs an uneven tap; a beginner need not pass a rhythm exam.
            self.intent=replace(self.intent,bpm=round(clamp(60/period,43.,210.)))
            self.deadline=now+60/self.intent.bpm
            self.state="SCHEDULED"
            return True
        return False

    def start_preset(self,now):
        """Explicit alternative when gesture counting is not useful."""
        if self.state not in ("STANDBY","ARMED","COUNT_IN"): return False
        self.deadline=now+60/self.intent.bpm
        self.state="SCHEDULED"
        return True

    def tick(self,now):
        if self.state=="SCHEDULED" and now>=self.deadline:
            self.state="PERFORMING"
            return True
        return False

    def hit(self,now,hand,melody_gate=False):
        if self.state in ("ENDING","RELEASING"):
            return None
        if self.state!="PERFORMING":
            self.cue(now,hand)
            return None
        if hand=="right" and (self.mode=="melody" or (self.mode=="auto" and melody_gate)):
            self.beats.clear()
            self.tempo_assist.reset()
            return "melody"
        conduct=self.mode=="conduct" or (self.mode=="auto" and self.tempo_dynamic and self.conducting)
        if conduct and hand=="right":
            if self.tempo_dynamic:
                self.intent=replace(self.intent,bpm=round(self.tempo_assist.tap(now,self.intent.bpm)))
            return "beat"
        if hand=="right": self.tempo_assist.reset()
        return "kick" if hand=="right" else "snare"
