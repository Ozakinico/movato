"""Notation-first listening gates, without AI or camera."""
import argparse
from pathlib import Path
from dataclasses import replace
from score_core import Score,Meter,Tempo,TempoMap
from tonal_score import Key,KEYS,compose_score
from metrical_rhythm import RhythmComposer,RhythmIntent,rhythm_voice
from score_export import save_score

def rhythm_score(bars,bpm,seed,meter,intent):
    patterns=RhythmComposer(seed,meter).bars(bars,intent,cadences=tuple(i for i in range(bars) if i%4==3 or i==bars-1))
    return Score(meter,TempoMap((Tempo(0,bpm),)),bars,(rhythm_voice(patterns,meter,flow=intent.flow),))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('rhythm','melody','harmony'),default='rhythm')
    p.add_argument('--key',choices=tuple(KEYS),default='C')
    p.add_argument('--mode',choices=('major','minor'),default='major')
    p.add_argument('--program',type=int,choices=range(128),default=0)
    p.add_argument('--bars',type=int,default=8)
    p.add_argument('--bpm',type=int,default=108)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--meter',type=int,choices=(2,3,4),default=4)
    p.add_argument('--density',type=float,default=.48)
    p.add_argument('--flow',type=float,default=.72)
    p.add_argument('--syncopation',type=float,default=0.)
    p.add_argument('--rest',type=float,default=.12)
    p.add_argument('--soundfont',type=Path)
    p.add_argument('--output',type=Path,default=Path('auditions/score-rhythm'))
    a=p.parse_args()
    if not 1<=a.bars<=64:p.error('bars 1–64')
    intent=RhythmIntent(a.density,a.flow,a.syncopation,a.rest)
    if a.stage=='rhythm':
        score=rhythm_score(a.bars,a.bpm,a.seed,Meter(a.meter),intent)
        score=replace(score,voices=(replace(score.voices[0],program=a.program),))
        report=None
    else:
        if a.bars<2:p.error('tonal stages need at least 2 bars')
        score,report=compose_score(a.bars,a.bpm,a.seed,Meter(a.meter),intent,Key(a.key,a.mode),a.program)
        if a.stage=='melody':score=replace(score,voices=score.voices[:1])
    save_score(a.output,score,a.soundfont,analysis=report)
    print(f'{score.bars} measures; {score.meter.numerator}/4; {a.bpm} BPM; {len(score.voices[0].symbols)} written symbols')
if __name__=='__main__':main()
