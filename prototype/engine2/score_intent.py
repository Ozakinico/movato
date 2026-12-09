"""Map recorded expression to an offline score trajectory.

No camera data, no timing alignment claim, no direct-note reconstruction.
Only the relative trajectory of performing-state controls is used.
"""
from dataclasses import replace
from bisect import bisect_right
import json,math
from pathlib import Path
from metrical_rhythm import RhythmIntent
from expectant_score import MusicalIntent

def bounded(x):
    x=float(x)
    if not math.isfinite(x):raise ValueError('non-finite intent')
    return max(0.,min(1.,x))

def from_control(values,base):
    energy=bounded(values.get('energy',base.energy))
    density=bounded(values.get('density',base.rhythm.density))
    flow=bounded(values.get('flow',base.rhythm.flow))
    articulation=bounded(values.get('articulation',.5))
    tension=bounded(values.get('tension',base.tension))
    presence=bounded(values.get('presence',.5))
    return replace(base,energy=energy,tension=tension,
        rhythm=replace(base.rhythm,density=density,flow=flow),
        drive=bounded(.48*density+.32*articulation+.20*energy),
        depth=bounded(.32+.44*energy+.24*presence))

def recorded_trajectory(path,bars,base):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('format')!='movato-dispatch-v1':raise ValueError('expected movato dispatch recording JSON')
    controls=[c for c in data.get('controls',[]) if c.get('state')=='PERFORMING']
    if not controls:raise ValueError('no performing controls in recording')
    controls.sort(key=lambda x:x['time'])
    times=[float(c['time']) for c in controls]
    if not all(math.isfinite(t) for t in times):raise ValueError('invalid control clock')
    out=[]
    for i in range(bars):
        t=times[0]+(times[-1]-times[0])*(i+.5)/bars
        a=max(0,bisect_right(times,t)-1);b=min(a+1,len(times)-1)
        ratio=(t-times[a])/(times[b]-times[a]) if times[b]>times[a] else 0.
        keys=set(controls[a]['intent'])&set(controls[b]['intent'])
        values={k:controls[a]['intent'][k]+ratio*(controls[b]['intent'][k]-controls[a]['intent'][k])
                for k in keys if isinstance(controls[a]['intent'][k],(int,float)) and isinstance(controls[b]['intent'][k],(int,float))}
        out.append(from_control(values,base))
    return tuple(out)

def test_trajectory(levels,base):
    # Independent controls with a moderate energy correlation for listening.
    # Not a claim that all these quantities can be inferred from body movement.
    return tuple(replace(base,energy=e,
        depth=bounded(base.depth+.45*(e-.5)),drive=bounded(base.drive+.35*(e-.5)),
        tension=bounded(base.tension+.22*(e-.5)),
        rhythm=replace(base.rhythm,density=bounded(base.rhythm.density+.40*(e-.5)))) for e in levels)
