"""Listening suite on the notation-first score core.

One underlying score, solo/harmony/groove/ensemble exports, optional actual
local model transition evidence and recorded expression trajectory.
"""
import argparse,json
from dataclasses import replace,asdict
from pathlib import Path
from score_core import Meter,PPQ
from tonal_score import Key,KEYS,compose_score
from metrical_rhythm import RhythmIntent
from expectant_score import MusicalIntent,compose_expectant
from score_groove import Groove
from score_arrangement import arrange_score,section_levels
from score_intent import recorded_trajectory,test_trajectory
from score_export import save_score
from ensembles import PRESETS

def model_proposals(model,bars,meter,bpm,seed,key,program,intents):
    # The Anticipatory checkpoint has a 30s context limit. Decode on exact
    # measure windows, rebase each result, and retain independent block context.
    seconds_per_bar=meter.numerator*60/bpm
    block=max(1,min(4,int(23/seconds_per_bar)))
    out=[]
    for start in range(0,bars,block):
        count=min(block,bars-start);span=count*seconds_per_bar;origin=start*seconds_per_bar
        p=intents[start+count//2]
        hlen=min(origin,6.,29.8-span);cut=origin-hlen
        context=tuple(replace(n,start=max(n.start,cut)-cut,duration=min(n.end,origin)-max(n.start,cut))
                      for n in out if min(n.end,origin)>max(n.start,cut))
        raw=model.generate(span,(seed+97*start)%2**32,profile='balanced',bpm=bpm,
            programs=(program,),tonal=(key.tonic,key.mode),history=context,history_seconds=hlen,
            register=.5,articulation=1-p.rhythm.flow,tension=p.tension,density=p.rhythm.density,
            flow=p.rhythm.flow,max_events=min(144,30*count))
        out.extend(replace(n,start=n.start+origin,duration=min(n.duration,span-n.start))
                   for n in raw if n.program==program and 0<=n.start<span)
    return tuple(out)

def make_studies(bars,bpm,seed,meter,intent,key,program,ensemble,curve,swing,push,model=None,controls=None,*,character_score=False,character=.72,candidates=3):
    levels=section_levels(bars,curve)
    intents=recorded_trajectory(controls,bars,intent) if controls else test_trajectory(levels,intent)
    levels=tuple(p.energy for p in intents)
    proposals=model_proposals(model,bars,meter,bpm,seed,key,program,intents) if model is not None else ()
    if character_score:
        from score_character import compose_character
        score,report=compose_character(bars,bpm,seed,meter,intent,key,program,model_notes=proposals,bar_intents=intents,character=character,candidates=candidates)
    else:score,report=compose_expectant(bars,bpm,seed,meter,intent,key,program,model_notes=proposals,bar_intents=intents)
    report.update(seed=seed,curve=curve,expression_source='recorded controls normalized to measures' if controls else 'synthetic test trajectory',
                  ai_enabled=model is not None,model_context='previous raw proposals, not played audio')
    groove=Groove(swing,push,.75,levels)
    depth=sum(p.depth for p in intents)/bars;drive=sum(p.drive for p in intents)/bars
    arranged,sections=arrange_score(score,report,seed,depth=depth,drive=drive,levels=levels,full=False)
    full,full_sections=arrange_score(score,report,seed,ensemble=ensemble,depth=depth,drive=drive,levels=levels,full=True)
    if character_score:
        from score_interlock import interlock
        arranged=interlock(arranged,score,report,drive=drive,depth=depth,levels=levels)
        full=interlock(full,score,report,drive=drive,depth=depth,levels=levels)
    return {
        'melody':(replace(score,voices=score.voices[:1]),report,None),
        'harmony':(score,report,None),
        'groove':(arranged,{**report,'sections':sections},groove),
        'ensemble':(full,{**report,'sections':full_sections,'ensemble':ensemble},groove),
    }

def main(*,v3=False):
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('suite','baseline','melody','harmony','groove','ensemble'),default='suite')
    if v3:
        p.add_argument('--character',type=float,default=.72)
        p.add_argument('--candidates',type=int,choices=range(1,7),default=3)
        p.add_argument('--previous',action='store_true',help='use Score v2 with identical inputs')
    p.add_argument('--bars',type=int,default=12)
    p.add_argument('--bpm',type=int,default=108)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--meter',type=int,choices=(2,3,4),default=4)
    p.add_argument('--key',choices=tuple(KEYS),default='C')
    p.add_argument('--mode',choices=('major','minor'),default='major')
    p.add_argument('--program',type=int,choices=range(128),default=0)
    p.add_argument('--ensemble',choices=tuple(PRESETS),default='orchestral')
    p.add_argument('--curve',choices=('steady','gentle','expansive','rhythmic'),default='expansive')
    p.add_argument('--density',type=float,default=.52)
    p.add_argument('--flow',type=float,default=.72)
    p.add_argument('--syncopation',type=float,default=.25)
    p.add_argument('--rest',type=float,default=.18)
    p.add_argument('--novelty',type=float,default=.32)
    p.add_argument('--tension',type=float,default=.48)
    p.add_argument('--depth',type=float,default=.66)
    p.add_argument('--drive',type=float,default=.58)
    p.add_argument('--swing',type=float,default=.06)
    p.add_argument('--push',type=float,default=.25)
    p.add_argument('--ai',action='store_true')
    p.add_argument('--device',choices=('cpu','mps'),default='cpu')
    p.add_argument('--controls',type=Path)
    p.add_argument('--soundfont',type=Path)
    p.add_argument('--output',type=Path,default=Path('auditions/score-v3' if v3 else 'auditions/score-v2'))
    a=p.parse_args()
    if not 2<=a.bars<=64 or not 43<=a.bpm<=210:p.error('bars 2–64; integer BPM 43–210')
    meter=Meter(a.meter);key=Key(a.key,a.mode)
    intent=MusicalIntent(RhythmIntent(a.density,a.flow,a.syncopation,a.rest),a.novelty,a.tension,a.depth,a.drive)
    if a.stage=='baseline':
        if a.ai or a.controls:p.error('baseline does not support AI or recorded controls')
        score,report=compose_score(a.bars,a.bpm,a.seed,meter,intent.rhythm,key,a.program)
        save_score(a.output,score,a.soundfont,analysis=report)
        return
    model=None
    if a.ai:
        from models import Anticipatory
        model=Anticipatory(a.device,cpu_threads=2)
    studies=make_studies(a.bars,a.bpm,a.seed,meter,intent,key,a.program,a.ensemble,a.curve,a.swing,a.push,model,a.controls,character_score=v3 and not a.previous,character=a.character if v3 else .72,candidates=a.candidates if v3 else 3)
    chosen=studies if a.stage=='suite' else {a.stage:studies[a.stage]}
    for name,(score,report,groove) in chosen.items():
        out=a.output.with_name(a.output.name+'-'+name) if a.stage=='suite' else a.output
        save_score(out,score,a.soundfont,analysis=report,groove=groove)
        print(f'{name}: {score.bars} measures; {len(score.voices)} voices; model notes {report["model_proposal_notes"]}; AI changed selected melody {report["model_changed_selected_melody"]}')
if __name__=='__main__':main()
