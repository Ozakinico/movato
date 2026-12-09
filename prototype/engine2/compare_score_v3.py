"""Score-native A/B diagnostics; do not treat these as a musical quality score."""
import argparse,json
from collections import Counter
from score_core import PPQ,Meter,sounding
from tonal_score import Key
from metrical_rhythm import RhythmIntent
from expectant_score import MusicalIntent
from audition_score_v2 import make_studies

def diagnostics(studies):
    solo=studies['melody'][0];arr=studies['groove'][0]
    melody=list(sounding(solo.voices[0]));attacks={n.start for n,_,_ in melody}
    values=[(end-n.start)/PPQ for n,end,_ in melody]
    groups=[[] for _ in range(solo.bars)]
    for n,end,_ in melody:groups[n.start//solo.meter.ticks].append((end-n.start)/PPQ)
    lower=[n.start for v in arr.voices if v.name!='melody' for n,_,_ in sounding(v)]
    steps=[b[0].pitch-a[0].pitch for a,b in zip(melody,melody[1:])]
    return dict(melody_attacks=len(values),duration_counts=dict(sorted(Counter(values).items())),
        uniform_bars=sum(len(set(v))<=1 for v in groups),
        rest_beats=round(sum(n.duration for n in solo.voices[0].symbols if n.pitch is None)/PPQ,3),
        distinct_attack_counts=len({len(v) for v in groups}),
        pitch_span=max(n.pitch for n,_,_ in melody)-min(n.pitch for n,_,_ in melody),
        leap_fraction=round(sum(abs(s)>=5 for s in steps)/max(1,len(steps)),3),
        accompaniment_off_melody_fraction=round(sum(t not in attacks for t in lower)/max(1,len(lower)),3),
        harmony_spans=len(studies['harmony'][1]['harmony']))

def compare(bars=12,bpm=108,seed=42):
    args=(bars,bpm,seed,Meter(),MusicalIntent(RhythmIntent(.52,.72,.25,.18),.32,.48,.66,.58),Key(),0,'orchestral','expansive',.06,.25)
    old=make_studies(*args)
    new=make_studies(*args,character_score=True)
    return {'seed':seed,'bars':bars,'bpm':bpm,'v2':diagnostics(old),'v3':diagnostics(new)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--bars',type=int,default=12);p.add_argument('--bpm',type=int,default=108)
    a=p.parse_args();print(json.dumps(compare(a.bars,a.bpm,a.seed),ensure_ascii=False))
