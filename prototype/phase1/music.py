"""Independent symbolic-music experiment. No camera, audio device or melo dependency."""
from dataclasses import dataclass
import math
import random

SCALES = {"major": (0,2,4,5,7,9,11), "minor": (0,2,3,5,7,8,10)}


def clamp(x, lo=0., hi=1.):
    return max(lo, min(hi, x))


@dataclass(frozen=True)
class Expression:
    energy: float = .42
    register: float = .5
    swing: float = 0.

    def normalized(self):
        return Expression(clamp(self.energy), clamp(self.register), clamp(self.swing, 0., .24))


@dataclass(frozen=True)
class Note:
    role: str
    pitch: int
    beat: float
    duration: float
    velocity: float
    offset: float = 0.
    source: str = "generated"


@dataclass(frozen=True)
class Bar:
    index: int
    root: int
    chord: tuple[int, ...]
    notes: tuple[Note, ...]


class Engine:
    """Stateful, seeded, one-bar candidate search. 4/4 tonal baseline, not a trained model."""
    def __init__(self, seed=42, mode="auto", tonic=None):
        self.rng = random.Random(seed)
        self.tonic = self.rng.randrange(12) if tonic is None else tonic % 12
        self.mode = self.rng.choice(("major", "minor")) if mode == "auto" else mode
        self.scale = SCALES[self.mode]
        self.index = 0
        self.roots = []
        self.previous_voicing = ()
        self.last_pitch = None
        self.motif = ()

    def pc(self, degree):
        return (self.tonic + self.scale[degree % 7]) % 12

    def choose(self, scored, temperature=.65):
        # Soft choice among good candidates, instead of a deterministic winner or unbounded noise.
        ordered = sorted(scored, key=lambda x: x[0], reverse=True)[:5]
        top = ordered[0][0]
        weights = [math.exp((s-top)/temperature) for s,_ in ordered]
        return self.rng.choices([v for _,v in ordered], weights=weights)[0]

    def harmony(self, expr, locked):
        previous = self.roots[-1] if self.roots else None
        prior = {self.pc(previous+i) for i in (0,2,4)} if previous is not None else set()
        scored = []
        for root in range(7):
            triad = tuple(self.pc(root+i) for i in (0,2,4))
            score = .45 * len(prior.intersection(triad))
            if previous is None:
                score += 1.3 if root in (0, 5) else 0.
            else:
                if root == previous:
                    score -= .65 + .55*(len(self.roots)>1 and self.roots[-2]==root)
                if (root-previous)%7 in (3,4):
                    score += .5
                score -= .16*self.roots[-4:].count(root)
            if self.index % 4 == 3:
                score += 1.1 if root in (0,4) else 0.
            if root == 6:
                score -= .85*(1-expr.energy)
            # Non-chord melody notes are legal; chord tones on strong beats get preference.
            for n in locked:
                if n.role in ("melody", "bass"):
                    score += (1.4 if n.beat%1 < .05 else .5) if n.pitch%12 in triad else 0.
            scored.append((score,(root,triad)))
        return self.choose(scored)

    def voice(self, chord):
        candidates = []
        for inversion in range(3):
            order = chord[inversion:]+chord[:inversion]
            for first in range(48,60):
                if first%12 != order[0]:
                    continue
                pitches=[first]
                for pc in order[1:]:
                    pitches.append(next(p for p in range(pitches[-1]+1,pitches[-1]+13) if p%12==pc))
                if pitches[-1] > 67:
                    continue
                target = self.previous_voicing or (52,57,62)
                score = -sum(abs(a-b) for a,b in zip(pitches,target))*.20
                score -= abs(sum(pitches)/3-57)*.08
                candidates.append((score,tuple(pitches)))
        return self.choose(candidates,.35)

    def rhythm(self, energy, role):
        # Compose a rhythmic partition, not select a stored one-bar pattern.
        tick = 0
        out = []
        while tick < 8:
            opts = [v for v in (1,2,3,4,6,8) if v <= 8-tick]
            target = (3.6-2.5*energy) if role=="melody" else (5.0-3.3*energy)
            weights = [math.exp(-abs(v-target)*.65)*(1.2 if v%2==0 else .8) for v in opts]
            step = self.rng.choices(opts, weights=weights)[0]
            rest = self.rng.random() < (.13 if role=="melody" else .08)*(1.25-energy)
            if not rest:
                out.append((tick/2,step/2))
            tick += step
        return out or [(0.,2.)]

    def generate(self, expression=Expression(), locked=()):
        e=expression.normalized()
        locked=tuple(locked)
        for n in locked:
            if not 0<=n.beat<4 or n.duration<=0 or n.beat+n.duration>4.00001:
                raise ValueError("locked notes must be inside this bar")
        occupied={n.role for n in locked}
        root,chord=self.harmony(e,locked)
        voicing=self.voice(chord)
        notes=list(locked)
        def add(role,pitch,beat,dur,vel):
            # Swing only generated offbeats. Shorten at the boundary instead of moving locked notes.
            shift=e.swing if abs(beat%1-.5)<.001 else 0.
            dur=min(dur,4-beat-shift)
            if dur>0:
                notes.append(Note(role,pitch,beat,dur,clamp(vel,.08,.9),shift))
        if "harmony" not in occupied:
            for p in voicing:
                add("harmony",p,0,3.85,.19+.17*e.energy)
            if e.energy>.70:
                add("harmony",voicing[-1]+12,2.5,1.05,.13+.12*e.energy)
        if "bass" not in occupied:
            previous_bass=None
            for i,(beat,dur) in enumerate(self.rhythm(e.energy,"bass")):
                pcs=(chord[0],) if i==0 else chord
                options=[p for p in range(35,51) if p%12 in pcs]
                target=previous_bass if previous_bass is not None else 43
                pitch=self.choose([(-abs(p-target)*.25,p) for p in options],.55)
                previous_bass=pitch
                add("bass",pitch,beat,dur*(.80+.15*(1-e.energy)),.35+.25*e.energy)
        phrase=[]
        if "melody" not in occupied:
            center=60+17*e.register
            for i,(beat,dur) in enumerate(self.rhythm(e.energy,"melody")):
                last=self.last_pitch if self.last_pitch is not None else round(center)
                remembered=self.motif[i%len(self.motif)] if self.motif else None
                options=[]
                for pitch in range(55,85):
                    if pitch%12 not in {self.pc(d) for d in range(7)}:
                        continue
                    strong=abs(beat%1)<.01
                    score=-abs(pitch-center)*.14-abs(pitch-last)*.19
                    if pitch%12 in chord:
                        score+=1.2 if strong else .45
                    if pitch==last:
                        score-=.65
                    if remembered is not None and self.index%4 in (1,2):
                        score-=abs((pitch-last)-remembered)*.16
                    if self.index%4==3 and beat>=2.5 and pitch%12==self.tonic:
                        score+=.9
                    options.append((score,pitch))
                pitch=self.choose(options,.60)
                phrase.append(pitch-last)
                self.last_pitch=pitch
                accent=.09 if abs(beat%1)<.01 else 0.
                add("melody",pitch,beat,dur*(.88-.20*e.energy),.38+.26*e.energy+accent)
        else:
            direct=sorted((n for n in locked if n.role=="melody"),key=lambda n:n.beat+n.offset)
            for n in direct:
                if self.last_pitch is not None:
                    phrase.append(n.pitch-self.last_pitch)
                self.last_pitch=n.pitch
        if phrase and (not self.motif or self.index%4==0 or "melody" in occupied):
            self.motif=tuple(phrase)
        result=Bar(self.index,root,chord,tuple(sorted(notes,key=lambda n:(n.beat+n.offset,n.role,n.pitch))))
        self.previous_voicing=voicing
        self.roots.append(root)
        self.roots=self.roots[-8:]
        self.index+=1
        return result
