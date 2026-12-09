"""Notation-first listening gates, without AI or camera."""
import argparse
from pathlib import Path
from score_core import Score,Meter,Tempo,TempoMap
from metrical_rhythm import RhythmComposer,RhythmIntent,rhythm_voice
from score_export import save_score

def rhythm_score(bars,bpm,seed,meter,intent):
    patterns=RhythmComposer(seed,meter).bars(bars,intent,cadences=tuple(i for i in range(bars) if i%4==3 or i==bars-1))
    return Score(meter,TempoMap((Tempo(0,bpm),)),bars,(rhythm_voice(patterns,meter,flow=intent.flow),))

def main():
    p=argparse.ArgumentParser()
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
    score=rhythm_score(a.bars,a.bpm,a.seed,Meter(a.meter),RhythmIntent(a.density,a.flow,a.syncopation,a.rest))
    save_score(a.output,score,a.soundfont)
    print(f'{score.bars} measures; {score.meter.numerator}/4; {a.bpm} BPM; {len(score.voices[0].symbols)} written symbols')
if __name__=='__main__':main()
