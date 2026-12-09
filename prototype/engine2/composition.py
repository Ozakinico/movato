"""Bounded musical memory; adaptive sections and thematic return.
No planned song duration or automatically triggered ending."""
from dataclasses import dataclass,replace
from events import Event
from motif import choose_fragment
from orchestration import RANGES

MAJOR=(1.,-.28,.35,-.25,.65,.3,-.35,.85,-.25,.45,-.18,.35)
MINOR=(1.,-.28,.35,.65,-.25,.35,-.35,.85,.45,-.25,.3,.1)

@dataclass(frozen=True)
class Theme:
    notes: tuple
    program: int

class Director:
    def __init__(self,programs):
        self.programs=tuple(programs)
        self.reset()
    def reset(self):
        self.theme=None
        self.themes=[]
        self.theme_index=0
        self.key=None
        self.key_candidate=None
        self.key_votes=0
        self.section_bars=0.
        self.key_silence=0.
        self.hist=[0.]*12
        self.last=()
        self.bars=0
        self.last_return=0
        self.state="introduction"
        self.energy=None
        self.peak=0.
    def estimate_tonal(self):
        total=sum(self.hist)
        if total<2:
            return None
        scores=sorted(((sum(self.hist[p]*profile[(p-root)%12] for p in range(12))/total,root,mode)
                       for root in range(12) for mode,profile in (("major",MAJOR),("minor",MINOR))),reverse=True)
        score,root,mode=scores[0]
        if sum(v>.12 for v in self.hist)<4 or score-scores[1][0]<.055:
            return None
        return root,mode
    def tonal(self):
        return self.key

    def observe(self,notes,intent,bars=1):
        ns=tuple(n for n in notes if n.program!=128)
        if ns:
            self.last=ns
        self.hist=[x*.94 for x in self.hist]
        for n in ns:
            self.hist[n.pitch%12]+=min(2.,n.duration*intent.bpm/60)*(.5+n.velocity/127)
        self.bars+=bars
        candidate=self.estimate_tonal()
        if candidate is not None:
            self.key_silence=0.
            if candidate==self.key_candidate:
                self.key_votes+=1
            else:
                self.key_candidate=candidate
                self.key_votes=1
            if self.key_votes>=2:
                self.key=candidate
        else:
            self.key_candidate=None
            self.key_votes=0
            self.key_silence+=bars
            if self.key_silence>=8:
                self.key=None
        old_state=self.state
        prev=intent.energy if self.energy is None else self.energy
        self.energy=prev*.65+intent.energy*.35
        self.peak=max(self.peak*.97,self.energy)
        if self.bars<=2:
            self.state="introduction"
        elif intent.energy-prev>.18:
            self.state="build"
        elif self.energy>.72:
            self.state="climax"
        elif prev-intent.energy>.18:
            self.state="contrast"
        elif self.peak-self.energy>.23:
            self.state="resolve"
        else:
            self.state="develop" if self.theme else "establish"
        self.section_bars=self.section_bars+bars if self.state==old_state else bars
        # Bounded library: main subject plus a contrasting motif, never a full history.
        if self.theme is None or (len(self.themes)<2 and self.state=='contrast'):
            for p in (*dict.fromkeys(n.program for n in ns if n.locked),*self.programs):
                by_onset={}
                for n in ns:
                    if n.program==p:
                        key=round(n.start/.035)
                        if key not in by_onset or n.pitch>by_onset[key].pitch:
                            by_onset[key]=n
                seq=choose_fragment(by_onset.values(),60/intent.bpm)
                if len(seq)>=3 and len({n.pitch for n in seq})>=3:
                    beat=60/intent.bpm
                    start=seq[0].start
                    motif=[]
                    for i,n in enumerate(seq):
                        length=min(n.duration/beat,2.)
                        if i+1<len(seq):
                            length=min(length,(seq[i+1].start-n.start)/beat)
                        motif.append(((n.start-start)/beat,length,n.pitch,n.velocity))
                    # Direct melody may define the theme, but AI plays the recalled
                    # motif on its own lead instrument rather than the direct channel.
                    new=Theme(tuple(motif),p if p in self.programs else self.programs[0])
                    contour=lambda th: tuple(b[2]-a[2] for a,b in zip(th.notes,th.notes[1:]))
                    if any(contour(new)==contour(old) for old in self.themes):
                        continue
                    self.themes.append(new)
                    self.theme=self.themes[0]
                    self.last_return=self.bars
                    break
    def recall(self,intent,seconds):
        if self.theme is None or self.bars-self.last_return<4 or self.state in ("contrast","climax","build"):
            return ()
        beat=60/intent.bpm
        shift=12 if intent.register>.82 else -12 if intent.register<.18 else 0
        factor=.85 if intent.articulation>.75 else 1.
        # Vary rhythmic scale only when it fits the upcoming phrase; contour survives.
        stretch=1.0
        if self.theme_index%3==1 and intent.energy>.55: stretch=.75
        elif self.theme_index%3==2 and intent.energy<.40: stretch=1.25
        result=[]
        selected=self.themes[self.theme_index%len(self.themes)] if self.themes else self.theme
        if max(t for t,_,_,_ in selected.notes)*beat*stretch>=seconds-.06:
            stretch=min(stretch,(seconds-.08)/max(.01,max(t for t,_,_,_ in selected.notes)*beat))
        for t,d,p,v in selected.notes:
            start=t*beat*stretch
            if start>=seconds-.06:
                break
            pitch=p+shift
            if not 0<=pitch<=127: pitch=p
            result.append(Event(start,min(d*beat*factor*stretch,seconds-start),pitch,selected.program,
                min(127,max(1,round(v*(.82+.35*intent.energy))))))
        if len(result)<3: return ()
        # Let a later recall pass to a preloaded color instrument only when
        # the full contour fits its register. No doubled lead, no new sample load.
        if self.theme_index%3==2 and self.state in ('develop','resolve') and intent.energy>=.35:
            choices=[]
            for program in self.programs[3:]:
                lo,hi=RANGES.get(program,(50,88))
                for octave in (0,-12,12):
                    if all(lo<=n.pitch+octave<=hi for n in result):
                        center=(lo+hi)/2
                        score=abs(sum(n.pitch+octave for n in result)/len(result)-center)+abs(octave)*.25
                        choices.append((score,program,octave))
            if choices:
                _,program,octave=min(choices)
                result=[replace(n,program=program,pitch=n.pitch+octave) for n in result]
        return tuple(result)
    def returned(self):
        self.last_return=self.bars
        self.theme_index+=1
    def close_notes(self,intent,duration=4.6,until=None,material=None):
        material=tuple(n for n in (self.last if material is None else material) if n.program!=128 and (until is None or n.start<until))
        if not material:
            return ()
        tonal=self.tonal()
        last_end=max(min(n.end,until) if until is not None else n.end for n in material)
        tail=[n for n in material if n.end>=last_end-.35]
        lead,bass=self.programs[:2]
        recent=max(tail,key=lambda n:(n.locked,n.program==lead,n.end,n.pitch))
        if tonal:
            root,mode=tonal
            pcs=(root,(root+(4 if mode=="major" else 3))%12,(root+7)%12)
        else:
            root=min(tail,key=lambda n:n.pitch).pitch%12
            pcs=tuple(dict.fromkeys([root]+[n.pitch%12 for n in sorted(tail,key=lambda n:-n.velocity)]))[:3]
        target=min((p for p in range(48,85) if p%12 in pcs),key=lambda p:abs(p-recent.pitch)+(.0 if p%12==root else 2.5))
        low=min((p for p in range(33,55) if p%12==root),key=lambda p:abs(p-43))
        v=round(50+32*intent.energy)
        out=[Event(0,duration,target,lead,v),Event(0,duration,low,bass,max(1,v-12))]
        if len(self.programs)>2 and len(pcs)>1:
            inner=min((p for p in range(48,73) if p%12 in pcs and p%12!=target%12),key=lambda p:abs(p-60),default=None)
            if inner is not None:
                out.append(Event(0,duration,inner,self.programs[2],max(1,v-20)))
        return tuple(out)

def weave_theme(notes,theme,profile,max_programs=6):
    if not theme:
        return tuple(notes)
    from arrangement import arrange
    # Theme constraints are generated, not user input. Preserve actual user locks.
    actual=tuple(n for n in notes if n.locked)
    free=tuple(n for n in notes if not n.locked)
    from arrangement import duplicate
    motif=tuple(n for n in theme if not any(duplicate(n,x) for x in actual))
    kept=arrange(free,actual+motif,profile,max_programs)
    return tuple(replace(n,locked=False) if n.locked and not any(
        (x.start,x.pitch,x.program)==(n.start,n.pitch,n.program) for x in actual) else n for n in kept)
