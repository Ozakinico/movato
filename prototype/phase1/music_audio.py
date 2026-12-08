"""Original synthesized timbres for auditioning the symbolic engine."""
import numpy as np


def render_note(note, bpm, rate):
    seconds=note.duration*60/bpm
    release={"harmony":.20,"bass":.08,"melody":.12}.get(note.role,.08)
    t=np.arange(max(1,int((seconds+release)*rate)),dtype=np.float64)/rate
    f=440*2**((note.pitch-69)/12)
    p=2*np.pi*f*t
    if note.role=="bass":
        wave=.76*np.sin(p)+.18*np.sin(2*p)+.06*np.sin(3*p)
        attack=.012
    elif note.role=="harmony":
        wave=.70*np.sin(p)+.19*np.sin(2*p)+.08*np.sin(3*p)+.03*np.sin(2*np.pi*f*1.003*t)
        attack=.065
    else:
        wave=.68*np.sin(p)+.22*np.sin(2*p)*np.exp(-t*3)+.10*np.sin(3*p)*np.exp(-t*6)
        attack=.012
    env=np.minimum(1,t/attack)*np.clip((seconds+release-t)/release,0,1)
    return np.asarray(wave*env*note.velocity*.30,dtype=np.float32)


def render_bar(bar,bpm,rate):
    return [((n.beat+n.offset)*60/bpm,render_note(n,bpm,rate)) for n in bar.notes if n.role in ("bass","harmony","melody")]
