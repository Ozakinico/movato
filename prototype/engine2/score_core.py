"""Notation-first score model (research prototype).

Integer ticks are musical time. A complete monophonic voice explicitly covers
each measure with notes/rests. Actual sounding duration is a rendering concern.
Ties are explicit, validated connections; never inferred from equal pitches.
"""
from dataclasses import dataclass,replace
from bisect import bisect_right
from fractions import Fraction
import math
from events import Event

PPQ=960
FIFTHS_MAJOR={'C':0,'G':1,'D':2,'A':3,'E':4,'B':5,'F#':6,'C#':7,'F':-1,'Bb':-2,'Eb':-3,'Ab':-4,'Db':-5,'Gb':-6,'Cb':-7}
FIFTHS_MINOR={'A':0,'E':1,'B':2,'F#':3,'C#':4,'G#':5,'D#':6,'A#':7,'D':-1,'G':-2,'C':-3,'F':-4,'Bb':-5,'Eb':-6,'Ab':-7}

def canonical_key(name,mode):
    if mode not in ('major','minor'):raise ValueError('unsupported mode')
    keys=FIFTHS_MAJOR if mode=='major' else FIFTHS_MINOR
    if name in keys:return name
    aliases={'major':{'D#':'Eb','G#':'Ab','A#':'Bb'},'minor':{'Db':'C#','Gb':'F#','Cb':'B'}}[mode]
    if name in aliases:return aliases[name]
    raise ValueError('unsupported key')

VALUES={240:('16th',0),480:('eighth',0),720:('eighth',1),
        960:('quarter',0),1440:('quarter',1),1920:('half',0),
        2880:('half',1),3840:('whole',0)}

@dataclass(frozen=True)
class Meter:
    numerator:int=4
    denominator:int=4
    def __post_init__(self):
        if self.denominator!=4 or self.numerator not in (2,3,4):
            raise ValueError('initial notation supports simple 2/4, 3/4, 4/4')
    @property
    def ticks(self):return self.numerator*PPQ
    def weight(self,tick):
        t=tick%self.ticks
        if t==0:return 4
        if t%PPQ==0:return 3 if self.numerator==4 and t==2*PPQ else 2
        return 1 if t%(PPQ//2)==0 else 0
    def position(self,tick):
        return tick//self.ticks+1,Fraction(tick%self.ticks,PPQ)+1

@dataclass(frozen=True)
class Tempo:
    tick:int
    bpm:int
    def __post_init__(self):
        if type(self.tick)!=int or self.tick<0 or type(self.bpm)!=int or not 1<=self.bpm<=400:
            raise ValueError('invalid integer tempo point')

@dataclass(frozen=True)
class TempoMap:
    points:tuple=(Tempo(0,108),)
    def __post_init__(self):
        if not self.points or self.points[0].tick!=0 or any(a.tick>=b.tick for a,b in zip(self.points,self.points[1:])):
            raise ValueError('tempo map must start at zero and be strictly ordered')
    def seconds(self,tick):
        if tick<0:raise ValueError('negative musical time')
        total=0.
        for i,p in enumerate(self.points):
            end=min(tick,self.points[i+1].tick) if i+1<len(self.points) else tick
            if end>p.tick:total+=(end-p.tick)*60/(p.bpm*PPQ)
            if end==tick:break
        return total

@dataclass(frozen=True)
class Symbol:
    start:int
    duration:int
    pitch:int|None
    velocity:int=76
    articulation:str='normal'
    tie_in:bool=False
    tie_out:bool=False
    role:str='unspecified'
    intent:str='ordinary'
    locked:bool=False
    def __post_init__(self):
        if type(self.start)!=int or self.start<0 or type(self.duration)!=int or self.duration not in VALUES:
            raise ValueError('use a supported notated value; split longer or complex values with ties')
        if self.pitch is not None and (type(self.pitch)!=int or not 0<=self.pitch<=127):
            raise ValueError('invalid pitch')
        if self.pitch is None and (self.tie_in or self.tie_out):raise ValueError('rest cannot be tied')
        if type(self.velocity)!=int or not 1<=self.velocity<=127:raise ValueError('invalid velocity')
        if self.articulation not in ('normal','legato','tenuto','staccato','accent'):raise ValueError('unknown articulation')
        if self.intent not in ('ordinary','syncopation','sustain','pickup','cadence','breath'):raise ValueError('unknown rhythmic intent')
    @property
    def end(self):return self.start+self.duration

@dataclass(frozen=True)
class Voice:
    name:str
    program:int
    symbols:tuple
    def __post_init__(self):
        if not self.name or type(self.program)!=int or not 0<=self.program<=127:raise ValueError('invalid voice')

@dataclass(frozen=True)
class Score:
    meter:Meter
    tempo:TempoMap
    bars:int
    voices:tuple
    key:str='C'
    mode:str='major'
    def __post_init__(self):
        if type(self.bars)!=int or self.bars<1 or not self.voices or len({v.name for v in self.voices})!=len(self.voices):
            raise ValueError('invalid score')
        object.__setattr__(self,'key',canonical_key(self.key,self.mode))
        if len(self.voices)>15:raise ValueError('maximum 15 pitched voices')
        if any(p.tick>=self.ticks for p in self.tempo.points):raise ValueError('tempo outside score')
        for v in self.voices:self.validate_voice(v)
    @property
    def ticks(self):return self.bars*self.meter.ticks
    def validate_voice(self,v):
        cursor=0;previous=None
        for s in v.symbols:
            if s.start!=cursor:raise ValueError(f'{v.name}: gap or overlap at {cursor}; use an explicit rest')
            if s.start//self.meter.ticks!=(s.end-1)//self.meter.ticks:
                raise ValueError('written note/rest crosses barline; split and explicitly tie notes')
            if s.tie_in!=(previous.tie_out if previous else False):raise ValueError('unpaired tie')
            if s.tie_in and (previous.pitch!=s.pitch or previous.locked!=s.locked):raise ValueError('tie changes pitch or authority')
            if s.tie_out and s.intent not in ('syncopation','sustain'):raise ValueError('tie requires explicit rhythmic intent')
            cursor=s.end;previous=s
        if cursor!=self.ticks or (previous and previous.tie_out):raise ValueError('incomplete voice or dangling tie')

def gate(articulation):
    return {'legato':.98,'tenuto':.96,'normal':.90,'staccato':.48,'accent':.88}[articulation]

def sounding_end(last,expressive=True):
    return last.end if not expressive else last.start+round(last.duration*gate(last.articulation))

def sounding(voice):
    """Yield (first symbol, end tick, last symbol); tied notes are one attack."""
    first=None
    for s in voice.symbols:
        if s.pitch is None:continue
        if not s.tie_in:first=s
        if not s.tie_out:
            yield first,s.end,s
            first=None

def render_voice(score,voice,*,expressive=True):
    notes=[]
    for first,end,last in sounding(voice):
        start=score.tempo.seconds(first.start)
        stop=score.tempo.seconds(sounding_end(last,expressive))
        notes.append(Event(start,stop-start,first.pitch,voice.program,first.velocity,first.locked))
    return tuple(notes)

def render_score(score,*,expressive=True):
    # Keep voices separately until export so two instruments with the same
    # program can still use independent MIDI channels.
    return {v.name:render_voice(score,v,expressive=expressive) for v in score.voices}

def ordinary_value(meter,start,duration):
    if duration not in VALUES or start<0 or start+duration>meter.ticks:return False
    if duration==meter.ticks:return start==0
    if duration>=PPQ and start%PPQ:return False
    if duration>=2*PPQ and meter.numerator==4 and start not in (0,2*PPQ):return False
    if duration in (480,720) and start%480:return False
    return not any(meter.weight(t)>meter.weight(start)
        for t in range(((start//PPQ)+1)*PPQ,start+duration,PPQ))

def split_value(start,duration,meter):
    """Split a tick span into legal written values without crossing bars.
    This is a notation utility, not a generator of syncopation."""
    if duration<=0 or start%240 or duration%240:raise ValueError('sixteenth resolution required')
    out=[];end=start+duration
    while start<end:
        limit=min(end,((start//meter.ticks)+1)*meter.ticks)
        d=max(x for x in VALUES if x<=limit-start and ordinary_value(meter,start%meter.ticks,x))
        out.append((start,d));start+=d
    return tuple(out)

def tied_note(start,duration,pitch,meter,**kwargs):
    pieces=split_value(start,duration,meter)
    intent=kwargs.pop('intent','sustain')
    return tuple(Symbol(t,d,pitch,tie_in=i>0,tie_out=i<len(pieces)-1,intent=intent,**kwargs)
        for i,(t,d) in enumerate(pieces))

def rest_span(start,duration,meter,**kwargs):
    return tuple(Symbol(t,d,None,**kwargs) for t,d in split_value(start,duration,meter))
