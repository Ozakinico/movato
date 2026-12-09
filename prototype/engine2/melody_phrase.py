"""Phrase-first monophonic composer. Musical beats until export.

Search entire 4–8 bar lines, before harmony or instrumentation are assigned.
A small subject, rhythm, broad contour, cadence and expressive register are
shared across the entire search. No reference-song material is used.
This is an offline experiment, not the live engine.
"""
from dataclasses import dataclass,replace
from statistics import median
import math,random
from events import Event

SCALES={'major':(0,2,4,5,7,9,11),'minor':(0,2,3,5,7,8,10)}

@dataclass(frozen=True)
class Attack:
    time: float
    span: float
    group: int
    index: int
    breath: bool=False

@dataclass(frozen=True)
class Subject:
    intervals: tuple
    rhythm: tuple=()
    source: str='rule'

@dataclass(frozen=True)
class Candidate:
    notes: tuple
    subject: Subject
    shape: str
    score: float
    diagnostics: dict

def clamp(v,a,b):return max(a,min(b,v))
def sign(v):return (v>0)-(v<0)

def metrics(notes,bpm):
    ns=sorted(notes,key=lambda n:n.start)
    if not ns:return {}
    steps=[b.pitch-a.pitch for a,b in zip(ns,ns[1:])]
    moving=[s for s in steps if s]
    leaps=[i for i,s in enumerate(steps) if abs(s)>=5]
    recover=[i for i in leaps if i+1<len(steps)]
    reversals=sum(a*b<0 for a,b in zip(moving,moving[1:]))
    zags=sum(a*b<0 and abs(a)>=3 and abs(b)>=3 for a,b in zip(steps,steps[1:]))
    return dict(notes=len(ns),range_semitones=max(n.pitch for n in ns)-min(n.pitch for n in ns),
        median_interval=round(median(map(abs,steps)),3) if steps else 0,
        max_interval=max(map(abs,steps),default=0),
        step_or_repeat_fraction=round(sum(abs(s)<=2 for s in steps)/max(1,len(steps)),3),
        leap_fraction=round(len(leaps)/max(1,len(steps)),3),
        leap_recovery_fraction=round(sum(steps[i]*steps[i+1]<0 and abs(steps[i+1])<=3 for i in recover)/len(recover),3) if recover else None,
        reversal_fraction=round(reversals/max(1,len(moving)-1),3),
        wide_zigzag_fraction=round(zags/max(1,len(steps)-1),3),
        median_note_beats=round(median(n.duration*bpm/60 for n in ns),3),
        median_gap_beats=round(median(max(0,b.start-a.end)*bpm/60 for a,b in zip(ns,ns[1:])),3) if steps else 0,
        held_fraction=round(sum(n.duration*bpm/60>=1.25 for n in ns)/len(ns),3),
        distinct_pitches=len({n.pitch for n in ns}))

def neural_subjects(notes,program,bpm):
    """Take melodic material, not an arbitrary polyphonic sequence.
    Prefer sequential attacks with meaningful duration; reject repeated or
    wildly leaping fragments. Quantized rhythm is a suggestion, not a lock."""
    beat=60/bpm
    grouped={}
    for n in sorted(notes,key=lambda n:(n.start,-n.duration,n.pitch)):
        if n.program!=program or n.locked:continue
        t=round(n.start/beat*4)/4
        if t not in grouped:grouped[t]=n
    line=[]
    for t,n in sorted(grouped.items()):
        if line and t-line[-1][0]<.45:continue
        line.append((t,n))
    candidates=[]
    for i in range(len(line)-2):
        seq=line[i:i+4]
        if len(seq)<3:continue
        ts=[t for t,_ in seq];ps=[n.pitch for _,n in seq]
        steps=[b-a for a,b in zip(ps,ps[1:])]
        if ts[-1]-ts[0]>6 or max(map(abs,steps))>9 or len(set(ps))<3:continue
        if max(ps)-min(ps)>12:continue
        gaps=tuple(clamp(round((b-a)*4)/4,.5,2.5) for a,b in zip(ts,ts[1:]))
        intervals=tuple(x-ps[0] for x in ps)
        score=sum(abs(x)<=2 for x in steps)-.7*sum(abs(x)>=5 for x in steps)
        score-=.6*sum(a*b<0 and abs(a)>=3 and abs(b)>=3 for a,b in zip(steps,steps[1:]))
        score+=.2*sum(n.duration/beat>=.65 for _,n in seq)
        candidates.append((score,Subject(intervals,gaps,'ai')))
    unique={}
    for score,sub in sorted(candidates,key=lambda x:-x[0]):
        unique.setdefault(sub.intervals,(score,sub))
    return tuple(s for _,s in list(unique.values())[:3])

class PhraseComposer:
    def __init__(self,seed,program=40,tonic=None,mode=None):
        self.rng=random.Random(seed)
        self.program=program
        self.tonic=self.rng.randrange(12) if tonic is None else tonic%12
        self.mode=self.rng.choice(('major','minor')) if mode is None else mode
        if self.mode not in SCALES:raise ValueError('mode must be major or minor')
        self.scale=tuple((self.tonic+x)%12 for x in SCALES[self.mode])
        self.subject=None
        self.previous=None
        self.previous_step=0
        self.previous_shape=None
        self.phrases=0
    def tonal(self):return self.tonic,self.mode
    def new_subject(self,p):
        # An interval cell with a consistent initial direction and one response.
        # Do not choose an unrelated pitch independently on each attack.
        direction=self.rng.choice((-1,1))
        a=direction*self.rng.choice((1,2,2,3,4,5))
        b=a+direction*self.rng.choice((1,2,3))
        c=b-direction*self.rng.choice((1,2,3))
        if self.rng.random()<.3:c=b+direction*2
        return Subject((0,a,b,c))
    def make_rhythm(self,bars,p,subject,bpm):
        total=4*bars;out=[]
        # Choose a two-bar rhythmic cell as a whole, including a structural
        # long note. The count is a range, not a note-by-note density impulse.
        lyrical=p.flow>.65 and p.drive<.65
        target=(2.15+2.7*p.density)*min(1.15,max(.72,115/bpm))
        if lyrical:target-=.45
        first_pattern=None
        for group,start in enumerate(range(0,total,8)):
            span=min(8,total-start)
            final=start+span==total
            breath=.25 if final or (group%2==1 and lyrical) else 0.
            pickup=.5 if group==0 and self.rng.random()<.25 else 0.
            end=span-breath
            units=round((end-pickup)*4)
            minimum=2
            goal=max(2,min(10,round(span/4*target)))
            if lyrical:goal=min(goal,5 if span==8 else 3)
            counts=list(range(max(2,goal-1),min(10,goal+1,units//minimum)+1))
            if not counts:counts=[2]
            candidates=[]
            # Build alternative partitions with deliberate terminal duration,
            # then compare the whole group for rhythm identity and variety.
            for _ in range(22):
                count=self.rng.choice(counts)
                left=units
                lengths=[]
                for k in range(count-1):
                    reserve=minimum*(count-k-2)+(6 if lyrical or final else 3)
                    opts=[x for x in (2,3,4,5,6,8,10,12) if x<=left-reserve]
                    if not opts:break
                    avg=units/count
                    neural=subject.rhythm[k]*4 if k<len(subject.rhythm) and group==0 else None
                    ref=first_pattern[k]*4 if first_pattern and k<len(first_pattern) and group%2==1 else None
                    weights=[math.exp(-abs(x-avg)*.16-(.22*abs(x-neural) if neural is not None else 0)-(.20*abs(x-ref) if ref is not None else 0)) for x in opts]
                    x=self.rng.choices(opts,weights)[0];lengths.append(x);left-=x
                if len(lengths)!=count-1 or left<minimum:continue
                lengths.append(left)
                if lyrical and max(lengths)<6:continue
                if final and lengths[-1]<6:continue
                score=.20*abs(count-goal)+.07*max(0,max(lengths)-12)
                if lyrical:score+=.25*sum(x<4 for x in lengths)
                score-=.16*min(3,len(set(lengths)))
                if group%2==1 and first_pattern:
                    score+=.13*sum(abs(x/4-y) for x,y in zip(lengths[:2],first_pattern[:2]))
                    score+=.12*abs(len(lengths)-len(first_pattern))
                if subject.rhythm and group==0:
                    score+=.08*sum(abs(x/4-y) for x,y in zip(lengths,subject.rhythm))
                candidates.append((score+self.rng.random()*.36,lengths))
            if candidates:
                _,lengths=min(candidates,key=lambda x:x[0])
                lengths=[x/4 for x in lengths]
            else:
                lengths=[(end-pickup)/2]*2
            if group==0 and span==8:first_pattern=tuple(lengths)
            t=start+pickup
            for i,d in enumerate(lengths):
                out.append(Attack(t,d,group,i,i==len(lengths)-1 and breath>0))
                t+=d
        return tuple(out)
    def search(self,attacks,bars,p,subject,shape,closing,center):
        total=bars*4
        # Range can expand with expression without making every interval large.
        width=round(9+9*p.width)
        low=max(48,center-width//2);high=min(96,center+(width+1)//2)
        pool=[q for q in range(low,high+1) if q%12 in self.scale]
        if len(pool)<4:raise RuntimeError('insufficient pitch range')
        tonic=self.tonic
        stable={(tonic+x)%12 for x in (0,7,4 if self.mode=='major' else 3)}
        end_pc={tonic} if closing else stable
        peak_at=self.rng.uniform(.43,.73)
        def envelope(x):
            if shape=='arch':return math.sin(math.pi*x)
            if shape=='rise':return x**.8 if x<peak_at else 1.-.55*(x-peak_at)/(1-peak_at)
            if shape=='fall':return 1.-x
            return .48+.34*math.sin(2*math.pi*x-.65)
        # Search all attacks jointly. Keep diverse ending pitch/direction states
        # rather than 40 copies of one short prefix.
        init=self.previous if self.previous is not None else center
        beams=[(0.,(),init,self.previous_step,0,0)]
        for i,a in enumerate(attacks):
            phase=a.time/total
            motif_index=a.index%len(subject.intervals)
            motif=subject.intervals[motif_index]
            if a.group%2 and motif_index>=2:motif=round(motif*.45)
            # A broad directional goal plus a recognisable local cell.
            target=center+(envelope(phase)-.5)*width*.76+.48*motif
            if i==len(attacks)-1:target=center-1 if closing else center+1
            options=pool if i!=len(attacks)-1 else [q for q in pool if q%12 in end_pc]
            if not options:options=pool
            states={}
            for cost,seq,prev,last_step,leaps,reps in beams:
                for q in options:
                    d=q-prev;ad=abs(d)
                    if seq and ad>7:continue
                    if not seq and self.previous is not None and ad>7:continue
                    if reps>=2 and d==0:continue
                    is_leap=ad>=5
                    if seq and is_leap and leaps>=max(1,round(len(attacks)*(.12+.10*p.drive))):continue
                    penalty=.29*abs(q-target)
                    if i or self.previous is not None:
                        penalty+=.16*ad+(.80 if ad>=5 else .12 if ad>=3 else 0)
                        if last_step and d:
                            if last_step*d<0:
                                penalty+=.28+(.95 if abs(last_step)>=3 and ad>=3 else 0)
                            if abs(last_step)>=5:
                                penalty+=1.7 if last_step*d>=0 or ad>3 else -.30
                        if len(seq)>=2 and q==seq[-2] and q!=prev:penalty+=.70
                        if len(seq)>=3 and q==seq[-3] and prev==seq[-2]:penalty+=.65
                        if d==0:penalty+=.32+reps*.55
                    if a.index==0 or a.span>=1.5:penalty+=0 if q%12 in stable else .20
                    # Match the first realised cell's interval contour in
                    # the answering group; permit a different final landing.
                    if a.group%2==1 and 0<a.index<=2 and len(seq)>a.index:
                        first_indices=[k for k,t in enumerate(attacks[:i]) if t.group==a.group-1]
                        if len(first_indices)>a.index:
                            expected=seq[first_indices[a.index]]-seq[first_indices[a.index-1]]
                            penalty+=.24*abs(d-expected)
                    if a.index>0 and motif_index>0 and seq:
                        expected=subject.intervals[motif_index]-subject.intervals[motif_index-1]
                        if a.group%2 and motif_index>=2:expected*=.45
                        penalty+=.20*abs(d-expected)
                    if i==len(attacks)-1:
                        if ad<=2 and ad>0:penalty-=.75
                        if closing and ad>4:penalty+=1.3
                    state=(cost+penalty,seq+(q,),q,d,leaps+int(is_leap and bool(seq)),reps+1 if d==0 and seq else 0)
                    key=(q,sign(d),ad>=5,state[4],state[5])
                    old=states.get(key)
                    if old is None or state[0]<old[0]:states[key]=state
            if not states:
                # An impossible constrained continuation is discarded; another
                # candidate/rhythm is considered, never silently insert a leap.
                return ()
            beams=sorted(states.values(),key=lambda x:(x[0],x[1]))[:36]
        # Score entire completed alternatives, including how much the line moves.
        def final_score(state):
            cost,seq,*_=state
            span=max(seq)-min(seq)
            ds=[b-a for a,b in zip(seq,seq[1:])]
            movement=sum(abs(d)<=2 and d!=0 for d in ds)/max(1,len(ds))
            return cost/len(seq)+.14*max(0,5-span)+.08*max(0,span-width)+.14*max(0,.40-movement)*10+.28*max(0,4-len(set(seq)))
        chosen=min(beams,key=lambda x:(final_score(x),x[1]))
        return chosen[1],final_score(chosen)
    def compose(self,bars,bpm,p,proposals=(),*,closing=False,candidates=5):
        if not 4<=bars<=8:raise ValueError('phrase length must be 4–8 bars')
        if not 43<=bpm<=210 or not 2<=candidates<=12:raise ValueError('invalid tempo or candidate count')
        # New subjects are evaluated together with remembered material, which
        # is preserved once selected. No replacement on every AI call.
        neural=tuple(s for group in proposals for s in neural_subjects(group,self.program,bpm))
        if self.subject is None:
            subjects=list(neural[:max(1,candidates-2)])+[self.new_subject(p) for _ in range(candidates)]
        else:
            s=self.subject
            transformed=Subject(tuple(round(x*.65) for x in s.intervals),s.rhythm,s.source)
            subjects=[s,s,transformed]+list(neural[:1])+[self.new_subject(p)]
        center=round(61+12*p.register)
        if self.previous is not None:center=round(.7*center+.3*self.previous)
        pool=[]
        for i in range(candidates):
            subject=subjects[i%len(subjects)]
            shape=self.rng.choice(('arch','rise','fall','wave'))
            if self.previous_shape==shape and i%2==0:shape='wave' if shape!='wave' else 'arch'
            attacks=self.make_rhythm(bars,p,subject,bpm)
            solved=self.search(attacks,bars,p,subject,shape,closing,center)
            if not solved:continue
            seq,line_cost=solved
            beat=60/bpm;ns=[]
            for j,(a,q) in enumerate(zip(attacks,seq)):
                # Durations reflect phrasing; repeated pitches retain a tiny
                # separation so MIDI rearticulation is unambiguous.
                gate=.97 if p.flow>.65 else .83 if p.flow>.43 else .63
                if a.breath:gate=min(gate,.94)
                d=a.span*gate
                if j+1<len(seq) and q==seq[j+1]:d=min(d,a.span-.04)
                arc=math.sin(math.pi*(a.time+.5*a.span)/(bars*4))
                vel=55+27*p.energy+13*arc+(3 if a.index==0 else 0)
                ns.append(Event(a.time*beat,max(.04,d)*beat,q,self.program,round(clamp(vel,1,127))))
            m=metrics(ns,bpm)
            # Shape ranking complements local search. Penalize both directionless
            # zigzag and near-static lines; don't optimize for zero leaps.
            score=.36*line_cost+2.8*m['wide_zigzag_fraction']+1.35*max(0,m['leap_fraction']-.18)
            score+=.65*max(0,m['reversal_fraction']-.50)+.12*max(0,5-m['range_semitones'])
            score+=.4*max(0,4-m['distinct_pitches'])+.45*max(0,.62-m['step_or_repeat_fraction'])
            if m['leap_recovery_fraction'] is not None:score+=.28*(1-m['leap_recovery_fraction'])
            if p.flow>.65 and p.drive<.65:score+=.40*max(0,.35-m['held_fraction'])
            if self.subject is not None and subject.intervals!=self.subject.intervals:score+=.24
            # Small preference for meaningful neural material, not guaranteed acceptance.
            if subject.source=='ai':score-=.06
            pool.append(Candidate(tuple(ns),subject,shape,round(score,6),m))
        if not pool:raise RuntimeError('no playable phrase candidates')
        chosen=min(pool,key=lambda x:x.score)
        if self.subject is None:self.subject=chosen.subject
        self.previous=chosen.notes[-1].pitch
        self.previous_step=chosen.notes[-1].pitch-chosen.notes[-2].pitch if len(chosen.notes)>1 else 0
        self.previous_shape=chosen.shape
        self.phrases+=1
        return chosen,tuple(pool)
