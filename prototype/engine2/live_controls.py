"""Hardware-independent gesture interpretation. Phase 1/4 experimental mappings."""
from dataclasses import dataclass
from statistics import median
import math


def clamp(x,lo=0.,hi=1.):
    return min(hi,max(lo,x))


@dataclass(frozen=True)
class Intent:
    bpm: float=108.
    energy: float=.45
    register: float=.5
    swing: float=0.
    articulation: float=.5
    tension: float=.5

    @property
    def profile(self):
        return "calm" if self.energy<.32 else "drive" if self.energy>.72 else "balanced"


class Controller:
    """A deliberate ready posture precedes either four taps or a conductor downbeat.
    Role gate: sustained raised/outward left hand selects conducting temporarily.
    Otherwise strikes are direct drums. These mappings are research hypotheses.
    """
    def __init__(self,bpm=108.):
        self.default_bpm=clamp(bpm,43.,210.)
        self.reset()

    def reset(self):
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
        self.mode=mode

    def update(self,now,tracked,ready=False,spread=None,height=None,gate=False):
        if self.state in ("ENDING","RELEASING"):
            return
        if not tracked:
            if self.state!="PERFORMING":
                self.reset()
            elif self.lost_since is None:
                self.lost_since=now
            self.conducting=False
            self.conduct_since=None
            self.last_motion=None
            self.beats.clear()
            return
        self.lost_since=None
        if self.state=="STANDBY":
            if not ready:
                self.ready_since=None
            elif self.ready_since is None:
                self.ready_since=now
            elif now-self.ready_since>=.45:
                self.arm(now)
        elif self.state=="ARMED" and now-self.armed_at>4.:
            self.reset()
        elif self.state=="COUNT_IN" and now-self.taps[-1]>1.5:
            self.reset()
        if self.state=="PERFORMING":
            if gate:
                if self.conduct_since is None:
                    self.conduct_since=now
                self.conducting=now-self.conduct_since>=.35
            else:
                self.conduct_since=None
                self.conducting=False
                self.beats.clear()
            dt=.033 if self.last_motion is None else clamp(now-self.last_motion,0.,.2)
            alpha=1-math.exp(-dt/.32)
            self.last_motion=now
            v=self.intent
            self.intent=Intent(v.bpm,v.energy+(clamp(spread)-v.energy)*alpha if spread is not None else v.energy,
                v.register+(clamp(height)-v.register)*alpha if height is not None else v.register,v.swing,v.articulation,v.tension)

    def cue(self,now,hand="right"):
        if self.state not in ("ARMED","COUNT_IN"):
            return False
        if hand=="left" and self.state=="ARMED":
            # A deliberate preparation + left downstroke. Default tempo is explicit,
            # not guessed from a single motion. Four right taps remain alternative.
            self.deadline=now
            self.state="SCHEDULED"
            return True
        if hand!="right":
            return False
        if self.taps and now-self.taps[-1]<.12:
            return False
        if self.taps and not .286<=now-self.taps[-1]<=1.395:
            self.taps.clear()
        self.taps.append(now)
        self.state="COUNT_IN"
        if len(self.taps)==4:
            gaps=[b-a for a,b in zip(self.taps,self.taps[1:])]
            period=median(gaps)
            if max(abs(g-period) for g in gaps)<=.18*period:
                v=self.intent
                self.intent=Intent(60/period,v.energy,v.register,v.swing,v.articulation,v.tension)
                self.deadline=now+period
                self.state="SCHEDULED"
                return True
            self.taps=[now]
        return False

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
            return "melody"
        conduct=self.mode=="conduct" or (self.mode=="auto" and self.conducting)
        if conduct and hand=="right":
            if self.beats and not .286<=now-self.beats[-1]<=1.395:
                self.beats.clear()
            self.beats.append(now)
            self.beats=self.beats[-4:]
            if len(self.beats)==4:
                gaps=[b-a for a,b in zip(self.beats,self.beats[1:])]
                period=median(gaps)
                if max(abs(g-period) for g in gaps)<=.18*period:
                    v=self.intent
                    target=clamp(60/period,43.,210.)
                    # Continuous bounded follow-up; phrase planner applies at next boundary.
                    step=clamp(target-v.bpm,-12.,12.)
                    self.intent=Intent(v.bpm+step*.6,v.energy,v.register,v.swing,v.articulation,v.tension)
            return "beat"
        return "kick" if hand=="right" else "snare"
