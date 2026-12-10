"""Score-preserving performance for generated material.

Anticipatory tokens contain no velocity. Derive bounded phrase and metrical
accent from the written music, preserving all pitches, timings and user locks.
No extra note gate or random jitter.
"""
from dataclasses import replace
import math
from score_core import sounding
from score_mix import role_for

def shape_neural(score,levels):
    if len(levels)!=score.bars:raise ValueError('one level per measure')
    out=[]
    for voice in score.voices:
        role=role_for(voice)
        attacks=tuple(sounding(voice))
        by_start={}
        for i,(first,end,last) in enumerate(attacks):
            if first.locked:continue
            bar=first.start//score.meter.ticks
            beat=(first.start%score.meter.ticks)/score.meter.ticks
            e=levels[bar]
            prev=attacks[i-1][0] if i else None
            nxt=attacks[i+1][0] if i+1<len(attacks) else None
            dur=(end-first.start)/score.meter.ticks
            base={'lead':71,'bass':65,'inner':61,'counter':64,'color':58}[role]
            accent=(score.meter.weight(first.start)-2)*1.7
            if role=='lead' and prev and nxt and first.pitch>max(prev.pitch,nxt.pitch):accent+=3
            if prev is not None and first.start-prev.end>score.meter.ticks*.20:accent+=2
            if dur>=.5:accent+=1.5
            arc=math.sin(math.pi*beat)*2
            velocity=max(42,min(100,round(base+19*(e-.5)+accent+arc)))
            by_start[first.start]=velocity
        symbols=[];vel=None
        for n in voice.symbols:
            if n.pitch is None or n.locked:
                symbols.append(n);vel=None;continue
            if not n.tie_in:vel=by_start.get(n.start,n.velocity)
            symbols.append(replace(n,velocity=vel if vel is not None else n.velocity))
        out.append(replace(voice,symbols=tuple(symbols)))
    return replace(score,voices=tuple(out))
