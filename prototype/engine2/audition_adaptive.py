"""Reproducible listening suite: one score engine, different expression paths.
The curves are test stimuli, not mandatory form or reference-song structure.
"""
import argparse,json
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

def audition(bars,seed,ensemble,bpm,curve,model=None,baseline=False,ending=True):
    programs=select_programs(ensemble)
    composer=Composer(seed,programs,bpm) if baseline else AdaptiveComposer(seed,programs,bpm)
    notes=[];trace=[];history=();clock=0.;duration=240/bpm
    for i in range(bars):
        v,p=expression(curve,i,bars,bpm)
        ideas=()
        if model is not None:
            # Same local checkpoint; actual multi-part proposals instead of fake AI.
            active=programs[:3]+programs[3:5]
            ideas=model.generate(duration,(seed+i+1)%2**32,profile=v.profile,bpm=bpm,
                 programs=active,tonal=composer.tonal(),history=history,history_seconds=duration if history else 0.,
                 register=v.register,articulation=v.articulation,tension=v.tension,density=v.density,flow=v.flow,max_events=72)
        raw=composer.compose(v,1,ideas) if baseline else composer.compose(v,1,ideas,palette=p,ending=ending and i==bars-1)
        ph=Phrase('model' if composer.used_model else 'fallback',clock,duration,v,raw,beats=tuple(clock+j*duration/4 for j in range(5)))
        fitted=align_generated(raw,ph)
        played=tuple(x.note for x in plan_playing(fitted,v))+(accompaniment(ph,ensemble) if baseline else adaptive_drums(ph,composer.last_trace,ensemble))
        history=played
        notes.extend(replace(n,start=n.start+clock) for n in played)
        row={'bar':i+1,'intent':asdict(v),'chords':composer.last_harmony} if baseline else dict(composer.last_trace[-1])
        row.update(model_proposal_notes=len(ideas),model_used=composer.used_model,notes=len(played))
        trace.append(row);clock+=duration
    return notes,trace,composer.tonal()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bars',type=int,default=24)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--bpm',type=int,default=108)
    p.add_argument('--ensemble',default='orchestral')
    p.add_argument('--curve',choices=tuple(CURVES),default='expansive')
    p.add_argument('--ai',action='store_true')
    p.add_argument('--baseline',action='store_true')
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
    notes,trace,key=audition(a.bars,a.seed,a.ensemble,a.bpm,a.curve,model,a.baseline,not a.open_ended)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    mid=a.output.with_suffix('.mid');write_midi(mid,notes,a.bpm)
    meta={'seed':a.seed,'bpm':a.bpm,'curve':a.curve,'ensemble':a.ensemble,'key':key,'ai':a.ai,'baseline':a.baseline,
          'bars':trace,'notes':[asdict(n) for n in notes]}
    a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    if a.soundfont:
        meta['audio']=render(mid,a.output.with_suffix('.wav'),a.soundfont)
        a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(f"{len(notes)} notes; {a.bars} bars; AI material used in {sum(t['model_used'] for t in trace)} bars")
if __name__=='__main__':main()
