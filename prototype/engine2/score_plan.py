"""Phrase-level musical state and harmonic planning for the adaptive composer.
No reference-song data, fixed song length, or mandatory sequence of sections.
Times are musical beats. State advances only when a score block is composed.
"""
from dataclasses import dataclass
import math,random

def clamp(x):return max(0.,min(1.,x))

@dataclass(frozen=True)
class Palette:
    energy: float
    tension: float
    density: float
    flow: float
    width: float
    brightness: float
    drive: float
    depth: float
    register: float
    articulation: float

    @classmethod
    def from_intent(cls,v,**overrides):
        # Optional offline controls; unknown live dimensions are weak proxies,
        # not claims to recognize a listener's emotions.
        values=dict(energy=v.energy,tension=v.tension,density=v.density,flow=v.flow,
            width=.28+.55*v.energy,brightness=.5,drive=.45*v.density+.55*v.articulation,
            depth=.25+.55*v.energy,register=v.register,articulation=v.articulation)
        values.update(overrides)
        return cls(**{k:clamp(x) for k,x in values.items()})

@dataclass(frozen=True)
class PhrasePlan:
    state: str
    length: int
    motif: str
    variation: str
    intensity: float
    texture: str

class Form:
    """Adaptive short-horizon plans. No countdown to an automatic ending."""
    def __init__(self,seed):
        self.rng=random.Random(seed)
        self.plan=None
        self.position=0
        self.index=0
        self.last_energy=None
        self.peak=0.
        self.age=0
    def next(self,p):
        old=self.plan
        self.peak=max(p.energy,self.peak*.985)
        previous=p.energy if self.last_energy is None else self.last_energy
        self.last_energy=previous*.72+p.energy*.28
        if old is None or self.position>=old.length:
            # Choose only at a phrase boundary; brief jitter cannot switch the entire ensemble.
            if old is None:state='establish'
            elif p.energy>.74 and p.depth>.60:state='expand'
            elif p.energy-previous>.14 or (p.drive>.7 and p.energy>.55):state='build'
            elif previous-p.energy>.15 or self.peak-p.energy>.32:state='release'
            elif p.energy<.32 and (old.state in ('expand','build') or self.age>=2):state='contrast'
            elif self.age>=2:
                state=self.rng.choice(('contrast','return','develop') if p.energy<.68 else ('return','develop','expand'))
            else:state='develop' if old.state!='contrast' else 'return'
            self.age=self.age+1 if old and state==old.state else 0
            motif='B' if state=='contrast' else 'A'
            variation='statement' if self.index==0 else self.rng.choice(
                ('fragment','answer','invert') if state=='contrast' else
                ('extend','sequence','augment') if state in ('build','expand') else
                ('augment','answer','return') if state=='release' else ('return','sequence','answer','extend'))
            length=self.rng.choice((2,3,4)) if state!='expand' else self.rng.choice((3,4,5))
            # Texture is affected separately by flow and drive, not just energy.
            texture='pulse' if p.drive>.67 else 'sustain' if p.flow>.66 else 'broken'
            self.plan=PhrasePlan(state,length,motif,variation,p.energy,texture)
            self.position=0
            self.index+=1
        result=self.plan,self.position
        self.position+=1
        return result

@dataclass(frozen=True)
class Chord:
    root: int
    pcs: tuple
    bass: int
    label: str
    function: str
    resolution: int|None=None

class Harmony:
    """Contextual chord candidates, inversions and controlled temporary chromaticism.
    The tonic stays stable in v1. Borrowed chords and secondary dominants are
    local color, not a claim to support arbitrary modulation.
    """
    def __init__(self,seed,tonic,mode):
        self.rng=random.Random(seed)
        self.tonic=tonic
        self.mode=mode
        self.scale=tuple((tonic+x)%12 for x in ((0,2,4,5,7,9,11) if mode=='major' else (0,2,3,5,7,8,10)))
        self.last=None
        self.recent=[]
    def triad(self,i,extended=False,inversion=0):
        pcs=tuple(self.scale[(i+j)%7] for j in ((0,2,4,6) if extended else (0,2,4)))
        return Chord(pcs[0],pcs,pcs[min(inversion,2)],str(i+1)+('7' if extended else ''),('T','P','T','P','D','T','D')[i])
    def candidates(self,p,closing=False):
        if self.last is None:return [self.triad(0)]
        if self.last.resolution is not None:
            return [self.triad(self.last.resolution)]
        if closing:return [self.triad(0)]
        out=[self.triad(i,extended=p.tension>.48 and i in (1,4,5)) for i in range(7)]
        # Minor-key leading-tone dominant; explicit resolution to tonic.
        t=self.tonic
        out.append(Chord((t+7)%12,tuple((t+x)%12 for x in (7,11,2,5)),(t+7)%12,'V7','D',0))
        if p.tension>.48:
            # Applied V of ii/IV/V/vi, followed by its target.
            for i in (1,3,4,5):
                r=(self.scale[i]+7)%12
                out.append(Chord(r,tuple((r+x)%12 for x in (0,4,7,10)),r,'V/'+str(i+1),'D',i))
            if self.mode=='major' and p.brightness<.65:
                out.append(Chord((t+5)%12,tuple((t+x)%12 for x in (5,8,0)),(t+5)%12,'iv','P',0))
            if self.mode=='minor' and p.brightness>.5:
                out.append(Chord((t+5)%12,tuple((t+x)%12 for x in (5,9,0)),(t+5)%12,'IV','P',None))
        return out
    def choose(self,p,plan,position,half,*,ending=False,hints=()):
        last=self.last
        closing=ending or (position==plan.length-1 and half==1 and plan.state in ('return','release'))
        choices=[self.triad(0)] if ending else self.candidates(p,closing=closing)
        scored=[]
        for ch in choices:
            score=0.
            if last:
                score+=.23*len(set(ch.pcs)&set(last.pcs))
                score+=.65 if (last.function,ch.function) in (('T','P'),('P','D'),('D','T')) else 0
                score-=.75 if ch.root==last.root else 0
                score-=.16*self.recent[-5:].count(ch.label)
            if ch.resolution is not None:
                score+=.5*p.tension-.45
                if half==1 and position==plan.length-1:score-=.7
            if ch.function=='D':score+=.6*(p.tension-.4)
            # Brightness is independent of density and energy: favor the
            # actual major/minor third of candidate colors rather than force a key.
            if (ch.root+4)%12 in ch.pcs:score+=.5*(p.brightness-.5)
            if (ch.root+3)%12 in ch.pcs:score-=.5*(p.brightness-.5)
            if plan.state=='release' and ch.function=='T':score+=.45
            if plan.state=='build' and ch.function=='P':score+=.35
            if position==plan.length-1 and half==0 and ch.function=='D':score+=.55
            if hints:score+=.18*sum(pc in ch.pcs for pc in set(hints))
            if ch.root==self.tonic and last is None:score+=2
            scored.append((score,ch))
        best=max(x[0] for x in scored)
        ch=self.rng.choices([x[1] for x in scored],[math.exp((x[0]-best)/.40) for x in scored])[0]
        # Passing inversion instead of a bass line that jumps root-to-root every time.
        if last and ch.function!='D' and not closing and p.flow>.45 and self.rng.random()<.36:
            dist=lambda pc:min((pc-last.bass)%12,(last.bass-pc)%12)
            b=min(ch.pcs[:3],key=lambda pc:(dist(pc),pc!=ch.root))
            ch=Chord(ch.root,ch.pcs,b,ch.label+('/inv' if b!=ch.root else ''),ch.function,ch.resolution)
        self.last=ch
        self.recent=(self.recent+[ch.label])[-12:]
        return ch
