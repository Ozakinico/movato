"""Role-aware channel mixing and optional measured offline stem balance.

CC7/10/91 give independent faders, stereo placement and reverb send.
Measured active RMS is a bounded gain aid, NOT perceived loudness/LUFS.
No per-stem peak normalization and no dynamic compression of the music.
"""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import math,wave
import numpy as np

@dataclass(frozen=True)
class ChannelMix:
    volume:int
    pan:int
    reverb:int
    role:str
    expression:tuple=()
    def __post_init__(self):
        if any(type(x)!=int or not 0<=x<=127 for x in (self.volume,self.pan,self.reverb,*self.expression)):raise ValueError('invalid MIDI mix')

def role_for(voice):
    if voice.name=='melody' or voice.name.startswith('lead'):return 'lead'
    if voice.name.startswith('bass'):return 'bass'
    if voice.name.startswith('inner'):return 'inner'
    if voice.name.startswith('counter'):return 'counter'
    return 'color'

def plan_mix(score,levels=()):
    if levels and (len(levels)!=score.bars or any(not 0<=x<=1 for x in levels)):raise ValueError('one energy level per measure')
    role_defaults={'lead':(108,52,24),'bass':(91,67,16),'inner':(75,76,30),'counter':(82,87,24),'color':(67,92,34)}
    # Approximate patch sensitivity priors, not measured calibration.
    trims={40:0,41:1,42:1,43:2,46:5,48:-6,60:-8,61:-11,68:-4,73:2,81:-7,89:-7}
    instruments={}
    for v in score.voices:
        r=role_for(v);instruments.setdefault(r,set()).add(v.program)
    # One instrument retains one position and fader across all notation lanes.
    # Polyphonic lanes are not distinct orchestral instruments.
    out={}
    for i,v in enumerate(score.voices):
        r=role_for(v);vol,pan,rev=role_defaults[r]
        # Several polyphonic lanes of the same role share its budget.
        vol=round(vol/max(1,len(instruments[r]))**.24)+trims.get(v.program,0)
        if r=='inner':pan=47 if sorted(instruments[r]).index(v.program)%2==0 else 79
        if r=='color':pan=(78,93,39,86)[sorted(instruments[r]).index(v.program)%4]
        if r=='lead':pan=55
        base,span={'lead':(91,27),'bass':(90,13),'inner':(80,22),'counter':(83,24),'color':(77,25)}[r]
        expression=tuple(round(base+span*x) for x in levels)
        out[v.name]=ChannelMix(max(35,min(117,vol)),pan,rev,r,expression)
    return out

def controls_for(voice,mix,score=None):
    if mix is None:return ()
    c=mix[voice.name]
    controls=[(0,7,c.volume),(0,10,c.pan),(0,91,c.reverb)]
    if score is not None and c.expression:
        # Smooth changes between measure-level intentions, distinct by role.
        from score_core import PPQ
        for i,a in enumerate(c.expression):
            b=c.expression[min(i+1,len(c.expression)-1)]
            for j in range(score.meter.numerator):
                controls.append((i*score.meter.ticks+j*PPQ,11,round(a+(b-a)*j/score.meter.numerator)))
    return tuple(controls)

def active_rms(data,rate=44100):
    # Measure only frames that contain meaningful audio, avoiding long rests
    # boosting the rare color instrument. Stereo mean-square, ~100 ms windows.
    width=max(1,rate//10)
    if len(data)==0:return 0.
    powers=np.array([np.mean(x*x) for i in range(0,len(data),width) if len(x:=data[i:i+width])])
    peak=float(np.max(powers))
    valid=powers[powers>max(1e-9,peak*.01)]
    return float(np.sqrt(np.mean(valid))) if len(valid) else 0.

def balance_stems(stems,roles,rate=44100):
    if not stems:raise ValueError('no stems')
    if set(stems)!=set(roles):raise ValueError('stem roles mismatch')
    if any(x.ndim!=2 or x.shape[1]!=2 or not np.all(np.isfinite(x)) for x in stems.values()):raise ValueError('invalid stereo stem')
    targets={'lead':1.,'bass':.66,'inner':.50,'counter':.60,'color':.39}
    rms={n:active_rms(x,rate) for n,x in stems.items()}
    leads=[v for n,v in rms.items() if roles[n]=='lead' and v>1e-5]
    ref=float(np.median(leads)) if leads else max(rms.values())
    gains={}
    counts={r:sum(roles[n]==r and rms[n]>1e-5 for n in stems) for r in targets}
    for n,v in rms.items():
        target=ref*targets[roles[n]]/max(1,counts[roles[n]])**.35
        # Maximum +/-6 dB; no amplification of silence.
        gains[n]=max(.5,min(2.,target/v)) if v>1e-5 else 1.
    out=np.zeros((max(len(x) for x in stems.values()),2),dtype=np.float64)
    for n,x in stems.items():out[:len(x)]+=x*gains[n]
    peak=float(np.max(np.abs(out))) if len(out) else 0.
    master=min(1.,.89/max(1e-9,peak))
    out*=master
    return out,dict(active_rms=rms,stem_gain=gains,master_gain=master,sample_peak=float(np.max(np.abs(out))) if len(out) else 0.,
        method='active RMS, bounded role gain; not LUFS or subjective loudness')

def read_wav(path):
    with wave.open(str(path),'rb') as w:
        if w.getsampwidth()!=2 or w.getnchannels()!=2:raise ValueError('expected stereo PCM16')
        return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').reshape(-1,2).astype(np.float64)/32768,w.getframerate()

def write_wav(path,data,rate):
    with wave.open(str(path),'wb') as w:
        w.setnchannels(2);w.setsampwidth(2);w.setframerate(rate)
        w.writeframes(np.rint(np.clip(data,-1.,32767/32768)*32768).astype('<i2').tobytes())

def instrument_groups(score,mix):
    groups={}
    for v in score.voices:
        k=(v.program,mix[v.name].role)
        groups.setdefault(k,[]).append(v)
    return groups

def render_stems(base,score,soundfont,mix,groove=None,*,expressive=True):
    from score_export import write_score_midi
    from export_take import render
    base=Path(base);folder=base.with_name(base.name+'-stems');folder.mkdir(parents=True,exist_ok=True)
    data={};roles={};rate=None;manifest={}
    # Render the complete instrument, including polyphony, with its original
    # fader and stereo location. Do not normalize each notation lane.
    for i,((program,role),voices) in enumerate(instrument_groups(score,mix).items()):
        name=f'{role}-{program}'
        solo=replace(score,voices=tuple(voices))
        path=folder/f'{i+1:02d}-{name}'
        midi=path.with_suffix('.mid');wav=path.with_suffix('.wav')
        write_score_midi(midi,solo,groove=groove,mix=mix,expressive=expressive)
        render(midi,wav,soundfont)
        x,r=read_wav(wav)
        if rate is not None and rate!=r:raise ValueError('stem sample rate mismatch')
        rate=r;data[name]=x.astype(np.float32);roles[name]=role
        manifest[name]=dict(program=program,file=str(wav.name),role=role,voices=[v.name for v in voices])
    balanced,report=balance_stems(data,roles,rate)
    write_wav(base.with_name(base.name+'-balanced.wav'),balanced,rate)
    report['stems']=manifest
    report['sample_rate']=rate
    report['seconds']=len(balanced)/rate
    return report
