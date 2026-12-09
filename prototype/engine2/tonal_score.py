"""Initial tonal composition on the shared notation core.

Conservative Western tonal profile for evaluation, not universal musical laws.
Jointly rank several phrase-level harmonic plans and melodic lines. No AI yet.
Written rhythm is immutable during the pitch and harmony search.
"""
from dataclasses import dataclass,asdict,replace
import math,random
from score_core import Score,Voice,Symbol,Tempo,TempoMap,PPQ,canonical_key
from metrical_rhythm import RhythmComposer,RhythmIntent,slot_symbols

KEYS={'C':0,'C#':1,'Db':1,'D':2,'D#':3,'Eb':3,'E':4,'F':5,'F#':6,'Gb':6,'G':7,'G#':8,'Ab':8,'A':9,'A#':10,'Bb':10,'B':11,'Cb':11}
SCALES={'major':(0,2,4,5,7,9,11),'minor':(0,2,3,5,7,8,10)}

@dataclass(frozen=True)
class Key:
    name:str='C'
    mode:str='major'
    def __post_init__(self):
        object.__setattr__(self,'name',canonical_key(self.name,self.mode))
    @property
    def tonic(self):return KEYS[self.name]
    @property
    def scale(self):return tuple((self.tonic+x)%12 for x in SCALES[self.mode])

@dataclass(frozen=True)
class Chord:
    degree:int
    pitches:tuple
    function:str
    label:str

def chord(key,degree):
    i=degree-1
    pcs=tuple(key.scale[(i+j)%7] for j in (0,2,4))
    if degree==5 and key.mode=='minor':pcs=(pcs[0],(pcs[0]+4)%12,pcs[2])
    labels=('I','ii','iii','IV','V','vi','vii°') if key.mode=='major' else ('i','ii°','III','iv','V','VI','VII')
    return Chord(degree,pcs,('T','P','T','P','D','T','D')[i],labels[i])

def phrase_boundaries(bars):
    # 2–5 bars per phrase; default 4 when possible. No fixed whole-song form.
    if bars<2:raise ValueError('tonal trial needs at least two bars')
    chunks=[];left=bars
    while left:
        n=min(4,left)
        if left-n==1:n=left
        chunks.append(n);left-=n
    end=0;out=[]
    for i,n in enumerate(chunks):
        end+=n
        out.append((end-1,'authentic' if i==len(chunks)-1 or i%2 else 'half'))
    return tuple(out)

def harmony_candidates(key,bars,boundaries,seed,limit=8):
    rng=random.Random(seed)
    ends=dict(boundaries);forced={}
    for bar,kind in boundaries:
        if kind=='half':forced[bar]=(5,)
        else:
            forced[bar]=(1,)
            if bar>0 and bar-1 not in ends:forced[bar-1]=(5,)
    beams=[(0.,())]
    for bar in range(bars):
        options=forced.get(bar,(1,) if bar==0 else (1,2,3,4,5,6))
        next_beams=[]
        for cost,seq in beams:
            for degree in options:
                ch=chord(key,degree);prev=seq[-1] if seq else None
                c=0.
                if prev:
                    if (prev.function,ch.function) in (('T','P'),('P','D'),('D','T')):c-=.45
                    if prev.degree==degree:c+=.20
                    if prev.function=='D' and ch.function=='P':c+=1.1
                    if prev.function=='D' and ch.function=='D':c+=.55
                    if degree==3:c+=.28
                    c-=.06*len(set(prev.pitches)&set(ch.pitches))
                if bar+1 in ends and ends[bar+1]=='half' and ch.function=='P':c-=.5
                if bar+1 in forced and forced[bar+1]==(5,) and ch.function=='P':c-=.4
                if bar-1 in ends and degree in (1,6):c-=.30
                c+=rng.uniform(0,.42)
                next_beams.append((cost+c,seq+(ch,)))
        beams=sorted(next_beams,key=lambda x:(x[0],tuple(c.degree for c in x[1])))[:max(limit*3,12)]
    return tuple(beams[:limit])

@dataclass(frozen=True)
class Attack:
    bar:int
    slot:object
    structural:bool
    cadence:str|None

def attacks_for(patterns,meter,boundaries):
    ends=dict(boundaries);out=[]
    for i,slots in enumerate(patterns):
        last=max(j for j,s in enumerate(slots) if not s.rest)
        for j,s in enumerate(slots):
            if s.rest:continue
            cad=ends.get(i) if j==last else None
            structural=(meter.weight(s.offset)>=3 or s.duration>=PPQ*1.5 or cad is not None or s.intent=='syncopation')
            out.append(Attack(i,s,structural,cad))
    return tuple(out)

def solve_line(key,meter,patterns,attacks,chords,boundaries,seed,program=0):
    rng=random.Random(seed)
    center=69+rng.choice((-2,0,2))
    pool=tuple(range(center-8,center+9))
    motif_direction=rng.choice((-1,1))
    motif_steps=rng.choice(((2,2,1),(2,1,2),(3,2,-1),(1,2,2)))
    # State: score, complete pitch path, whether last note needs resolution,
    # previous interval. Keep multiple paths with different pitches/directions.
    beams=[(0.,(),False,0)]
    phrase_start=0;ends=dict(boundaries)
    for i,a in enumerate(attacks):
        ch=chords[a.bar];allowed=set(ch.pitches)
        if a.cadence=='authentic':allowed={key.tonic}
        if a.cadence=='half':allowed={ch.pitches[0],ch.pitches[2]}
        phrase_end=next(b for b,_ in boundaries if b>=a.bar)
        phrase_start=next((b+1 for b,_ in reversed(boundaries) if b<a.bar),0)
        progress=(a.bar-phrase_start+a.slot.offset/meter.ticks)/max(1,phrase_end-phrase_start+1)
        target=center+motif_direction*3*math.sin(math.pi*progress)
        if a.cadence:target=center-1
        possible=[q for q in pool if q%12 in allowed or (not a.structural and q%12 in key.scale)]
        states={}
        for cost,seq,pending,previous_step in beams:
            prev=seq[-1] if seq else center
            for q in possible:
                nonchord=q%12 not in ch.pitches
                step=q-prev;ad=abs(step)
                if seq and ad>7:continue
                if a.cadence and q%12 not in allowed:continue
                if nonchord:
                    # Short weak passing/neighbor tone must be entered by step
                    # from a chord tone and leave by step to a chord tone.
                    if a.structural or a.slot.duration>=PPQ or not seq or pending or not 0<ad<=2:continue
                    # No unresolved tone across a rest, barline or phrase end.
                    if i+1>=len(attacks):continue
                    nxt=attacks[i+1]
                    if nxt.bar!=a.bar or nxt.slot.offset!=a.slot.offset+a.slot.duration:continue
                    old=attacks[i-1]
                    if old.bar!=a.bar or old.slot.offset+old.slot.duration!=a.slot.offset:continue
                if pending and (nonchord or not 0<ad<=2):continue
                pen=.12*abs(q-target)+.13*ad
                if ad>=5:pen+=.85
                if seq and abs(previous_step)>=5 and (previous_step*step>=0 or ad>3):pen+=1.5
                if seq and step==0:pen+=.40
                if len(seq)>=2 and q==seq[-2] and step:pen+=.48
                if len(seq)>=3 and q==seq[-2]==seq[-3]==seq[-1]:pen+=1.8
                if previous_step*step<0 and abs(previous_step)>=3 and ad>=3:pen+=.8
                if nonchord:pen-=.08
                if i and a.bar==attacks[i-1].bar and a.slot.offset<2*PPQ:
                    ix=sum(x.bar==a.bar for x in attacks[:i])-1
                    expected=motif_direction*motif_steps[ix%len(motif_steps)]
                    pen+=.10*abs(step-expected)
                # Match realised intervals of a related rhythmic bar, not
                # an unrelated random motif per measure.
                ref=a.bar-2
                if ref>=0 and tuple((s.duration,s.rest) for s in patterns[ref])==tuple((s.duration,s.rest) for s in patterns[a.bar]):
                    here=[j for j,x in enumerate(attacks[:i]) if x.bar==a.bar]
                    there=[j for j,x in enumerate(attacks[:i]) if x.bar==ref]
                    k=len(here)
                    if k>0 and k<len(there):pen+=.28*abs(step-(seq[there[k]]-seq[there[k-1]]))
                if a.cadence:
                    pen+=.28*max(0,ad-2)
                    if a.cadence=='authentic' and seq:
                        # Leading tone to tonic and dominant-to-tonic melodic
                        # closure are both possible; never force one melody.
                        if prev%12==(key.tonic-1)%12 and step==1:pen-=1.0
                state=(cost+pen,seq+(q,),nonchord,step)
                k=(q,pending,nonchord,(step>0)-(step<0),abs(step)>=5)
                if k not in states or state[0]<states[k][0]:states[k]=state
        if not states:return None
        beams=sorted(states.values(),key=lambda x:(x[0],x[1]))[:36]
    valid=[x for x in beams if not x[2]]
    if not valid:return None
    def score(x):
        seq=x[1];span=max(seq)-min(seq)
        return x[0]/len(seq)+.18*max(0,5-span)+.22*max(0,4-len(set(seq)))
    best=min(valid,key=lambda x:(score(x),x[1]))
    return best[1],score(best)

def choose_voicing(ch,prior=None):
    # Three monophonic accompaniment voices with ordered ranges.
    # Complete triad, no pitch duplication across the two inner voices.
    candidates=[]
    for b in range(36,53):
        if b%12!=ch.pitches[0]:continue
        for low in range(50,65):
            if low<=b or low%12 not in ch.pitches[1:]:continue
            for high in range(low+3,min(73,low+13)):
                if high%12 not in ch.pitches[1:] or high%12==low%12:continue
                old=prior or (43,56,63)
                cost=.25*abs(b-old[0])+.55*abs(low-old[1])+.55*abs(high-old[2])
                cost+=.08*abs(b-43)+.08*abs(low-56)+.08*abs(high-63)
                if prior:
                    for i,j in ((0,1),(0,2),(1,2)):
                        pitches=(b,low,high)
                        same=(pitches[j]-pitches[i])%12==(prior[j]-prior[i])%12
                        motion=(pitches[i]-prior[i])*(pitches[j]-prior[j])>0
                        if same and motion and (pitches[j]-pitches[i])%12 in (0,7):cost+=1.6
                candidates.append((cost,(b,low,high)))
    return min(candidates)[1]

def compose_score(bars,bpm,seed,meter,intent,key=Key(),program=0):
    boundaries=phrase_boundaries(bars)
    patterns=RhythmComposer(seed,meter).bars(bars,intent,cadences=tuple(b for b,_ in boundaries))
    attacks=attacks_for(patterns,meter,boundaries)
    candidates=[]
    for hcost,chords in harmony_candidates(key,bars,boundaries,seed^0x2C19):
        solution=solve_line(key,meter,patterns,attacks,chords,boundaries,seed^0x45A7,program)
        if solution is None:continue
        pitches,mcost=solution
        candidates.append((mcost+.25*hcost/max(1,bars),chords,pitches))
    if not candidates:raise RuntimeError('no tonal candidate; rhythm or key needs review')
    _,chords,pitches=min(candidates,key=lambda x:x[0])
    symbols=[];idx=0;roles=[]
    for bar,slots in enumerate(patterns):
        for s in slots:
            start=bar*meter.ticks+s.offset
            pitch=None if s.rest else pitches[idx]
            if s.rest:role='rest'
            elif pitch%12 in chords[bar].pitches:role='chord_tone'
            else:
                prev,nxt=pitches[idx-1],pitches[idx+1]
                role='neighbor' if prev==nxt else 'passing'
            if not s.rest:
                roles.append(dict(tick=start,pitch=pitch,role=role,chord=chords[bar].label))
                idx+=1
            art='legato' if intent.flow>.65 else 'normal' if intent.flow>.4 else 'staccato'
            symbols.extend(slot_symbols(start,s,pitch,meter,69+meter.weight(s.offset)*4,art,role))
    melody=Voice('melody',program,tuple(symbols))
    lower=[[],[],[]];old=None
    for bar,ch in enumerate(chords):
        voicing=choose_voicing(ch,old);old=voicing
        for j,pitch in enumerate(voicing):
            # A measure of harmony is sustained as one written note, not a
            # mandatory new chord each beat. 2/4, 3/4 and 4/4 have legal values.
            lower[j].append(Symbol(bar*meter.ticks,meter.ticks,pitch,57 if j==0 else 48,
                'tenuto',role='bass' if j==0 else 'inner'))
    voices=(melody,Voice('bass',0,tuple(lower[0])),Voice('inner 1',0,tuple(lower[1])),Voice('inner 2',0,tuple(lower[2])))
    score=Score(meter,TempoMap((Tempo(0,bpm),)),bars,voices,key.name,key.mode)
    report=dict(phrases=[dict(end_measure=b+1,cadence=c) for b,c in boundaries],
                harmony=[dict(measure=i+1,**asdict(c)) for i,c in enumerate(chords)],
                melody_roles=roles,harmonic_candidates=len(candidates),
                profile='conservative tonal study, one harmony per measure')
    return score,report
