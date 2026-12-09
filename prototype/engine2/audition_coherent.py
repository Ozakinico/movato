"""Offline A/B using the same continuous live composer. No camera or real-time deadline.
Optional actual local model inference for each next phrase; audio via FluidSynth CLI.
"""
import argparse,json
from pathlib import Path
from dataclasses import replace,asdict
from coherent import Composer
from ensembles import select_programs
from live_controls import Intent
from live_plan import Phrase,Request
from rhythm import align_generated,accompaniment
from playing import plan_playing
from midi_io import write_midi
from export_take import render

def audition(bars,seed,ensemble,bpm,model=None):
    programs=select_programs(ensemble)
    composer=Composer(seed,programs,bpm)
    notes=[];trace=[];history=();clock=0.
    duration=240/bpm
    for i in range(bars):
        # Same explicit expression trajectory for both runs.
        e=(.25,.48,.82,.40)[min(3,i*4//bars)]
        v=Intent(bpm,e,.42+.2*e,0.,.2+.55*e,.35+.25*e,.24+.68*e,.85-.55*e)
        ideas=()
        if model is not None:
            from live import generate_ideas
            req=Request(0,i+1,v,duration,history,duration if history else 0.,tonal=composer.tonal())
            ideas=generate_ideas(model,req,(seed+i+1)%2**32,programs)
        raw=composer.compose(v,1,ideas)
        ph=Phrase('model' if composer.used_model else 'fallback',clock,duration,v,raw,
                  beats=tuple(clock+j*duration/4 for j in range(5)))
        fitted=align_generated(raw,ph)
        played=tuple(x.note for x in plan_playing(fitted,v))+accompaniment(ph,ensemble)
        history=played
        notes.extend(replace(n,start=n.start+clock) for n in played)
        trace.append({'bar':i+1,'intent':asdict(v),'chords':composer.last_harmony,
                      'model_proposal_notes':len(ideas),'model_used':composer.used_model,'notes':len(played)})
        clock+=duration
    return notes,trace,composer.tonal()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bars',type=int,default=8)
    p.add_argument('--bpm',type=int,default=108)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--ensemble',default='orchestral')
    p.add_argument('--ai',action='store_true')
    p.add_argument('--device',choices=('cpu','mps'),default='cpu')
    p.add_argument('--soundfont',type=Path)
    p.add_argument('--output',type=Path,default=Path('auditions/coherent'))
    a=p.parse_args()
    if not 1<=a.bars<=64 or not 43<=a.bpm<=210:p.error('bars 1–64, BPM 43–210')
    model=None
    if a.ai:
        from models import Anticipatory
        model=Anticipatory(a.device,cpu_threads=2)
    notes,trace,key=audition(a.bars,a.seed,a.ensemble,a.bpm,model)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    mid=a.output.with_suffix('.mid')
    write_midi(mid,notes,a.bpm)
    meta={'seed':a.seed,'bpm':a.bpm,'ensemble':a.ensemble,'key':key,'ai':a.ai,'bars':trace,
          'notes':[asdict(n) for n in notes]}
    a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    if a.soundfont:
        meta['audio']=render(mid,a.output.with_suffix('.wav'),a.soundfont)
        a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(f"{len(notes)} notes; AI proposals accepted: {sum(t['model_used'] for t in trace)}/{len(trace)}")
if __name__=='__main__':main()
