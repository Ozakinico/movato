"""Compare raw local model output, score-preserving adaptation and Score v3.
The AI is the actual composer in neural mode. No external generation API.
"""
import argparse,json
from pathlib import Path
from dataclasses import replace,asdict
from score_core import Meter,PPQ,sounding
from tonal_score import Key
from expectant_score import MusicalIntent
from metrical_rhythm import RhythmIntent
from score_character import compose_character
from score_arrangement import arrange_score,section_levels
from score_interlock import interlock
from score_intent import test_trajectory,recorded_trajectory
from ensembles import PRESETS,select_programs
from neural_score import generate_music,to_score,learned_anchors
from score_mix import plan_mix
from score_export import save_score
from midi_io import write_midi
from export_take import render
from events import Event

def baseline(bars,bpm,seed,meter,key,intent,programs,ensemble,intents):
    score,report=compose_character(bars,bpm,seed,meter,intent,key,0,bar_intents=intents,candidates=3)
    levels=tuple(p.energy for p in intents)
    arranged,sections=arrange_score(score,report,seed,ensemble=ensemble,depth=intent.depth,drive=intent.drive,
                                    levels=levels,full=True,stable_lead=True,custom_programs=programs)
    arranged=interlock(arranged,score,report,drive=intent.drive,depth=intent.depth,levels=levels)
    return score,arranged,{**report,'sections':sections}

def source_anchors(score,program):
    factor=60/(score.tempo.points[0].bpm*PPQ)
    # Complete written melody of the existing score. Keep duration and pitch
    # exactly, no performance gate. Locked only for infilling the other tracks.
    return tuple(Event(n.start*factor,(end-n.start)*factor,n.pitch,program,n.velocity,True)
        for n,end,_ in sounding(score.voices[0]))

def make_comparison(model,bars,bpm,seed,meter,key,intent,ensemble,curve,*,candidates=2,conditioned=False,lead_first=False,directed=False,recall=.55,controls=None,profile='balanced',block_bars=4,programs=None):
    programs=select_programs(ensemble,custom=programs)
    intents=recorded_trajectory(controls,bars,intent) if controls else test_trajectory(section_levels(bars,curve),intent)
    base,arranged,report=baseline(bars,bpm,seed,meter,key,intent,programs,ensemble,intents)
    if sum((conditioned,lead_first,directed))>1:raise ValueError('choose one composition mode')
    if directed:
        from neural_director import DirectorConfig,compose_directed
        raw,trace=compose_directed(model,bars,bpm,meter,key,programs,intents,seed,DirectorConfig(block_bars,candidates,recall))
        score,adaptation=to_score(raw,bars,bpm,meter,key,programs)
        return raw,score,arranged,dict(seed=seed,mode='directed neural composition',requested_programs=programs,
            model_revision=getattr(model,'revision',None),director=trace,blocks=[],adaptation=adaptation,baseline=report,
            energy_levels=[p.energy for p in intents],raw_notes=[asdict(n) for n in raw])
    lead_trace=[]
    if lead_first:
        anchors,lead_trace=learned_anchors(model,bars,bpm,meter,key,programs[0],intents,seed,candidates=candidates,block_bars=block_bars)
    else:anchors=source_anchors(base,programs[0]) if conditioned else ()
    raw,trace=generate_music(model,bars,bpm,meter,key,programs,intents,seed,candidates=candidates,anchors=anchors,
                             profile=profile,block_bars=block_bars)
    score,adaptation=to_score(raw,bars,bpm,meter,key,programs)
    return raw,score,arranged,dict(seed=seed,mode='learned melody + infill' if lead_first else 'melody-conditioned infill' if conditioned else 'joint multi-instrument generation',lead_generation=lead_trace,
        requested_programs=programs,model_revision=getattr(model,'revision',None),blocks=trace,
        adaptation=adaptation,baseline=report,energy_levels=[p.energy for p in intents],raw_notes=[asdict(n) for n in raw])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bars',type=int,default=8)
    p.add_argument('--bpm',type=int,default=108)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--meter',type=int,choices=(2,3,4),default=4)
    p.add_argument('--key',default='C');p.add_argument('--mode',choices=('major','minor'),default='major')
    p.add_argument('--ensemble',choices=tuple(PRESETS),default='chamber')
    p.add_argument('--programs',type=lambda s:tuple(int(x) for x in s.split(',')))
    p.add_argument('--curve',choices=('steady','gentle','expansive','rhythmic'),default='expansive')
    p.add_argument('--candidates',type=int,choices=range(1,5),default=2)
    p.add_argument('--block-bars',type=int,choices=range(1,9),default=4)
    p.add_argument('--profile',choices=('raw','balanced','calm','drive'),default='balanced')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--conditioned',action='store_true')
    group.add_argument('--lead-first',action='store_true')
    group.add_argument('--directed',action='store_true')
    p.add_argument('--recall',type=float,default=.55)
    p.add_argument('--density',type=float,default=.52)
    p.add_argument('--flow',type=float,default=.72)
    p.add_argument('--tension',type=float,default=.48)
    p.add_argument('--depth',type=float,default=.66)
    p.add_argument('--drive',type=float,default=.58)
    p.add_argument('--controls',type=Path)
    p.add_argument('--device',choices=('cpu','mps'),default='cpu')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--soundfont',type=Path)
    p.add_argument('--stems',action='store_true')
    p.add_argument('--no-phrasing',action='store_true',help='keep model constant velocity in mixed export')
    p.add_argument('--output',type=Path,default=Path('auditions/neural'))
    a=p.parse_args()
    if not 2<=a.bars<=64 or not 43<=a.bpm<=210:p.error('bars 2–64; BPM 43–210')
    if a.stems and not a.soundfont:p.error('--stems needs --soundfont')
    from models import Anticipatory
    model=Anticipatory(a.device,offline=a.offline,cpu_threads=2)
    raw,score,base,report=make_comparison(model,a.bars,a.bpm,a.seed,Meter(a.meter),Key(a.key,a.mode),
        MusicalIntent(RhythmIntent(a.density,a.flow,.25,.18),.32,a.tension,a.depth,a.drive),a.ensemble,a.curve,candidates=a.candidates,conditioned=a.conditioned,lead_first=a.lead_first,directed=a.directed,recall=a.recall,controls=a.controls,
        profile=a.profile,block_bars=a.block_bars,programs=a.programs)
    out=a.output;out.parent.mkdir(parents=True,exist_ok=True)
    raw_path=out.with_name(out.name+'-raw')
    write_midi(raw_path.with_suffix('.mid'),raw,a.bpm)
    if a.soundfont:report['raw_audio']=render(raw_path.with_suffix('.mid'),raw_path.with_suffix('.wav'),a.soundfont)
    out.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    # Preserve learned timing. The mixed version adds role-specific phrasing
    # and channel mix; --no-phrasing isolates channel mix alone.
    from neural_performance import shape_neural
    performed=score if a.no_phrasing else shape_neural(score,report['energy_levels'])
    for label,s in (('hybrid-unmixed',score),('hybrid',performed),('baseline',base)):
        path=out.with_name(out.name+'-'+label)
        save_score(path,s,a.soundfont,analysis=report['adaptation'] if label.startswith('hybrid') else report['baseline'],
                   mix=None if label=='hybrid-unmixed' else plan_mix(s,report['energy_levels']),
                   expressive=label=='baseline',stems=a.stems and label=='hybrid')
    print(json.dumps(report['adaptation']))
    if a.directed:print('director:',json.dumps({k:v for k,v in report['director'].items() if k not in ('windows','theme')}))
    else:print('model notes:',sum(b['candidates'][b['chosen']]['model_notes'] for b in report['blocks']))
if __name__=='__main__':main()
