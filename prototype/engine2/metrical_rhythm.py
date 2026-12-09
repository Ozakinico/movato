"""Generate notated rhythm by measure and metrical hierarchy, not elapsed seconds.

Candidate construction respects beat groups; related bars reuse or transform
rhythm. Syncopation is a deliberate opt-in operation, not a rounding accident.
"""
from dataclasses import dataclass,replace
import math,random
from score_core import Meter,PPQ,VALUES,Symbol,Voice,split_value

@dataclass(frozen=True)
class RhythmIntent:
    density:float=.48
    flow:float=.72
    syncopation:float=.0
    rest:float=.12
    def __post_init__(self):
        if any(not math.isfinite(x) or not 0<=x<=1 for x in (self.density,self.flow,self.syncopation,self.rest)):
            raise ValueError('rhythmic parameters must be 0–1')

@dataclass(frozen=True)
class Slot:
    offset:int
    duration:int
    rest:bool=False
    intent:str='ordinary'

def legal_value(meter,start,duration):
    """Default notation keeps weak attacks from obscuring stronger beat groups.
    A stronger attack may sustain across weaker beats; not every beat needs an
    attack. Compound meters and tuplets are future work."""
    if duration not in VALUES or start<0 or start+duration>meter.ticks:return False
    if duration==meter.ticks:return start==0
    if duration>=PPQ and start%PPQ:return False
    if duration>=2*PPQ and meter.numerator==4 and start not in (0,2*PPQ):return False
    if duration==720 and start%480:return False
    if duration==480 and start%480:return False
    for t in range(((start//PPQ)+1)*PPQ,start+duration,PPQ):
        if meter.weight(t)>meter.weight(start):return False
    return True

def pattern_key(slots):return tuple((s.duration,s.rest) for s in slots)

class RhythmComposer:
    def __init__(self,seed,meter=Meter()):
        self.rng=random.Random(seed);self.meter=meter
        self.motif=None
    def candidate(self,p,cadence=False,reference=None):
        m=self.meter
        # Dynamic programming: one best diverse path per (time, attack count).
        # Each expansion uses a legal written value, with explicit rests.
        states={(0,0):[(0.,())]}
        target=m.numerator*(.50+1.05*p.density)
        if p.flow>.72:target*=.82
        for start in range(0,m.ticks,240):
            keys=[k for k in states if k[0]==start]
            for k in keys:
                for score,seq in states[k]:
                    for d in VALUES:
                        if not legal_value(m,start,d):continue
                        for is_rest in (False,True):
                            if is_rest and (d>PPQ or (not seq and p.rest<.25) or (seq and seq[-1].rest)):continue
                            if d==240 and p.density<.65:continue
                            end=start+d
                            if cadence and end==m.ticks and (is_rest or d<PPQ):continue
                            weight=m.weight(start)
                            cost=.20*abs(d/PPQ-(1.45 if p.flow>.60 else .85))
                            if is_rest:cost+=.85-2.1*p.rest+.25*weight
                            else:
                                cost+=.23*(4-weight)/4
                                if d<PPQ and p.flow>.65:cost+=.17
                            if reference and len(seq)<len(reference):
                                r=reference[len(seq)]
                                cost+=.10*abs(d-r.duration)/PPQ+.20*(is_rest!=r.rest)
                            cost+=self.rng.uniform(-.32,.32)
                            item=Slot(start,d,is_rest,'cadence' if cadence and end==m.ticks else 'breath' if is_rest else 'ordinary')
                            key=(end,k[1]+int(not is_rest))
                            pool=states.setdefault(key,[])
                            pool.append((score+cost,seq+(item,)))
                            pool.sort(key=lambda x:x[0]);del pool[3:]
        finished=[]
        for (t,n),pool in states.items():
            if t!=m.ticks or n==0:continue
            for score,seq in pool:
                score+=.42*abs(n-target)
                score+=.17*max(0,2-len({s.duration for s in seq}))
                if cadence:score-=.30*min(2.,seq[-1].duration/PPQ)
                finished.append((score,seq))
        if not finished:raise RuntimeError('no legal rhythm')
        finished.sort(key=lambda x:x[0])
        choices=finished[:min(6,len(finished))]
        best=choices[0][0]
        return self.rng.choices([s for _,s in choices],[math.exp((best-x)/.28) for x,_ in choices])[0]
    def syncopate(self,slots,p):
        # Shift an attack from a strong/secondary beat to its preceding
        # eighth, explicitly mark intent. Written values remain valid and
        # inside the measure. Applied only when requested and possible.
        if self.rng.random()>=p.syncopation:return slots
        choices=[]
        for i,(a,b) in enumerate(zip(slots,slots[1:])):
            if a.rest or b.rest or b.offset%PPQ or self.meter.weight(b.offset)<2:continue
            if a.duration-480 in VALUES and b.duration+480 in VALUES:
                if legal_value(self.meter,a.offset,a.duration-480):
                    choices.append(i)
        if not choices:return slots
        i=self.rng.choice(choices);a,b=slots[i:i+2]
        return slots[:i]+(replace(a,duration=a.duration-480),replace(b,offset=b.offset-480,duration=b.duration+480,intent='syncopation'))+slots[i+2:]
    def bars(self,count,p,*,cadences=()):
        if count<1:raise ValueError('positive measure count')
        out=[]
        for i in range(count):
            cadence=i in cadences
            if self.motif is None:
                self.motif=self.candidate(p,cadence=False)
            if i%4==2 and not cadence:
                pattern=self.motif
            else:pattern=self.candidate(p,cadence,reference=self.motif if i%4 in (1,2) else None)
            if not cadence:pattern=self.syncopate(pattern,p)
            out.append(pattern)
        return tuple(out)

def slot_symbols(start,slot,pitch,meter,velocity,articulation,role):
    # Explicit tie across the stronger beat for syncopation. Keep the
    # notated accent and original attack time; do not reattack on the beat.
    pieces=((start,slot.duration),)
    if slot.intent=='syncopation' and pitch is not None:
        boundary=(start//PPQ+1)*PPQ
        if start<boundary<start+slot.duration:
            pieces=split_value(start,boundary-start,meter)+split_value(boundary,start+slot.duration-boundary,meter)
    return tuple(Symbol(t,d,pitch,velocity,articulation,tie_in=i>0,tie_out=i<len(pieces)-1,
        role=role,intent=slot.intent) for i,(t,d) in enumerate(pieces))

def rhythm_voice(patterns,meter,program=0,pitch=60,flow=.72):
    symbols=[]
    for bar,slots in enumerate(patterns):
        for s in slots:
            t=bar*meter.ticks+s.offset
            weight=meter.weight(s.offset)
            vel=65+weight*5
            if s.intent=='syncopation':vel+=8
            art='legato' if flow>.65 else 'normal' if flow>.42 else 'staccato'
            symbols.extend(slot_symbols(t,s,None if s.rest else pitch,meter,vel,art,'pulse'))
    return Voice('rhythm',program,tuple(symbols))
