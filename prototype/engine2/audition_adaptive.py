"""Reproducible listening suite: one score engine, different expression paths.
The curves are test stimuli, not mandatory form or reference-song structure.
"""
import argparse,json,math
from dataclasses import asdict,replace
from pathlib import Path
from adaptive import AdaptiveComposer,adaptive_drums
from coherent import Composer
from ensembles import select_programs
from score_plan import Palette
from live_controls import Intent
from live_plan import Phrase,Request
from rhythm import align_generated,accompaniment
from playing import plan_playing
from midi_io import write_midi
from export_take import render
from lyric import connect_score,melody_metrics

# Independent expression controls: e, tension, density, flow, width, brightness, drive, depth.
CURVES={
 'expansive':((.24,.30,.28,.80,.48,.55,.28,.32),(.56,.50,.56,.65,.73,.62,.60,.64),(.30,.41,.34,.84,.63,.40,.30,.44),(.88,.68,.75,.57,.95,.72,.83,.94),(.28,.27,.24,.86,.66,.55,.25,.40)),
 'intimate':((.23,.25,.26,.88,.26,.47,.22,.25),(.34,.44,.35,.81,.36,.40,.30,.32),(.26,.31,.28,.91,.30,.59,.24,.30)),
 'rhythmic':((.52,.30,.58,.38,.48,.72,.78,.50),(.68,.50,.70,.34,.65,.64,.90,.64),(.42,.36,.46,.50,.42,.62,.65,.40),(.73,.56,.75,.32,.68,.76,.93,.72)),
 'suspended':((.27,.63,.25,.89,.72,.25,.18,.53),(.36,.81,.32,.86,.81,.28,.22,.61),(.21,.38,.21,.93,.70,.41,.17,.48)),
}
def expression(name,i,bars,bpm):
    curve=CURVES[name]
    x=i/max(1,bars-1)*(len(curve)-1)
    a=min(len(curve)-1,int(x));b=min(a+1,len(curve)-1)
    values=[u+(v-u)*(x-a) for u,v in zip(curve[a],curve[b])]
    e,t,d,f,w,bright,drive,depth=values
    v=Intent(bpm,e,.43+.20*w,0.,1-f,t,d,f,.5)
    return v,Palette.from_intent(v,width=w,brightness=bright,drive=drive,depth=depth)

def audition(bars,seed,ensemble,bpm,curve,model=None,baseline=False,ending=True,ai_window=2,fragmented=False):
    programs=select_programs(ensemble)
    composer=Composer(seed,programs,bpm) if baseline else AdaptiveComposer(seed,programs,bpm,lyrical=not fragmented)
    if ai_window not in (1,2,4):raise ValueError('AI window must be 1, 2 or 4 bars')
    notes=[];trace=[];history=();clock=0.;duration=240/bpm
    block=();block_start=0
    for i in range(bars):
        v,p=expression(curve,i,bars,bpm)
        ideas=()
        if model is not None:
            # Decode a multi-bar phrase, retain timing/contour across bars.
            # Actual rendered prior notes (not future reservations) condition it.
            if i%ai_window==0:
                block_start=i
                span=min(ai_window,bars-i)*duration
                hlen=min(clock,6.,29.9-span)
                # With 43 BPM and four bars, leave at least 0.1s headroom.
                hlen=max(0.,hlen);cut=clock-hlen
                context=tuple(replace(n,start=max(n.start,cut)-cut,duration=min(n.end,clock)-max(n.start,cut))
                    for n in notes if min(n.end,clock)>max(n.start,cut))
                active=programs[:3]+programs[3:5]
                block=model.generate(span,(seed+i+1)%2**32,profile=v.profile,bpm=bpm,
                     programs=active,tonal=composer.tonal(),history=context,history_seconds=hlen,
                     register=v.register,articulation=v.articulation,tension=v.tension,density=v.density,flow=v.flow,max_events=min(240,72*ai_window))
            start=(i-block_start)*duration
            ideas=tuple(replace(n,start=n.start-start,duration=min(n.duration,start+duration-n.start))
                for n in block if start<=n.start<start+duration)
        raw=composer.compose(v,1,ideas) if baseline else composer.compose(v,1,ideas,palette=p,ending=ending and i==bars-1)
        ph=Phrase('model' if composer.used_model else 'fallback',clock,duration,v,raw,beats=tuple(clock+j*duration/4 for j in range(5)))
        fitted=align_generated(raw,ph)
        played=tuple(x.note for x in plan_playing(fitted,v))+(accompaniment(ph,ensemble) if baseline else adaptive_drums(ph,composer.last_trace,ensemble))
        history=played
        notes.extend(replace(n,start=n.start+clock) for n in played)
        row={'bar':i+1,'intent':asdict(v),'chords':composer.last_harmony} if baseline else dict(composer.last_trace[-1])
        row.update(model_proposal_notes=len(ideas),model_used=composer.used_model,notes=len(played))
        trace.append(row);clock+=duration
    if not baseline and not fragmented:notes=list(connect_score(notes,trace,bpm))
    return notes,trace,composer.tonal()

def performance_controls(notes,trace,bpm):
    """MIDI CC11 per sounding instrument. Shaped phrase envelopes, not master
    gain pumping. Offline export only; the live CC path is unchanged."""
    programs=sorted({n.program for n in notes if n.program!=128})
    duration=240/bpm
    result=[]
    for p in programs:
        # Stable moderate stereo spacing, identical for repeat renders.
        pan=64 if p in (32,33,38,43) else 43+(p*17)%43
        result.append((0.,p,10,pan))
        previous=None
        for i,row in enumerate(trace):
            x=row.get('palette',row.get('intent',{}));e=x.get('energy',.5)
            pos=row.get('position',0);length=row.get('phrase_length',2)
            arc=math.sin(math.pi*(pos+.5)/length)
            role=row.get('roles',{}).get(p,'support')
            base=74+28*e+9*arc+(5 if role=='lead' else -3 if role in ('support','double') else 0)
            target=round(max(50,min(120,base)))
            if previous is None:previous=target
            for step in range(4):
                frac=step/4
                value=round(previous+(target-previous)*frac+3*math.sin(math.pi*frac))
                result.append(((i+frac)*duration,p,11,max(0,min(127,value))))
            previous=target
    return tuple(result)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bars',type=int,default=24)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--bpm',type=int,default=108)
    p.add_argument('--ensemble',default='orchestral')
    p.add_argument('--curve',choices=tuple(CURVES),default='expansive')
    p.add_argument('--ai',action='store_true')
    p.add_argument('--ai-window',type=int,choices=(1,2,4),default=2)
    p.add_argument('--static-mix',action='store_true',help='disable phrase CC expression and stereo placement')
    p.add_argument('--baseline',action='store_true')
    p.add_argument('--fragmented',action='store_true',help='compare previous Adaptive phrasing without lyrical planning or ties')
    p.add_argument('--open-ended',action='store_true')
    p.add_argument('--device',choices=('cpu','mps'),default='cpu')
    p.add_argument('--soundfont',type=Path)
    p.add_argument('--output',type=Path,default=Path('auditions/adaptive'))
    a=p.parse_args()
    if not 1<=a.bars<=128 or not 43<=a.bpm<=210:p.error('bars 1–128, BPM 43–210')
    model=None
    if a.ai:
        from models import Anticipatory
        model=Anticipatory(a.device,cpu_threads=2)
    notes,trace,key=audition(a.bars,a.seed,a.ensemble,a.bpm,a.curve,model,a.baseline,not a.open_ended,a.ai_window,a.fragmented)
    controls=() if a.static_mix or a.baseline else performance_controls(notes,trace,a.bpm)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    mid=a.output.with_suffix('.mid');write_midi(mid,notes,a.bpm,controls=controls)
    meta={'seed':a.seed,'bpm':a.bpm,'curve':a.curve,'ensemble':a.ensemble,'key':key,'ai':a.ai,'baseline':a.baseline,
          'bars':trace,'notes':[asdict(n) for n in notes],'melody_metrics':melody_metrics(notes,trace,a.bpm),'fragmented':a.fragmented,'controls':controls,'ai_window':a.ai_window,'static_mix':a.static_mix or a.baseline}
    a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    if a.soundfont:
        meta['audio']=render(mid,a.output.with_suffix('.wav'),a.soundfont)
        a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(f"{len(notes)} notes; {a.bars} bars; AI material used in {sum(t['model_used'] for t in trace)} bars")
if __name__=='__main__':main()
