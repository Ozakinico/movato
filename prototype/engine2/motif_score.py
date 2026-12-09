"""Motif-first rhythmic plans and phrase-level selection for Score v3.

Generate small legal rhythmic cells, not fixed songs or arbitrary equal notes.
Keep a recognizable opening cell, vary the response, reserve long arrivals and
contrast. The same notation, harmonic obligations and tempo are preserved.
"""
from dataclasses import replace
from functools import lru_cache
import math,random
from score_core import PPQ,VALUES
from metrical_rhythm import Slot,legal_value,pattern_key,RhythmComposer

@lru_cache(maxsize=64)
def partitions(meter,start,end,min_value):
    if start==end:return ((),)
    out=[]
    for d in VALUES:
        if d<min_value or start+d>end or not legal_value(meter,start,d):continue
        for tail in partitions(meter,start+d,end,min_value):
            out.append((Slot(start,d),)+tail)
    return tuple(out)

def cell(meter,start,end,p,rng,kind,reference=()):
    # Distinct cells can be built from the same values; selection rewards a
    # coherent long/short pattern and penalizes a succession of equal attacks.
    target=(end-start)/PPQ*(.70+1.10*p.density)
    if kind=='subject':target+=.65
    if kind=='answer':target-=.20
    if kind=='develop':target+=.50
    if kind=='arrival':target-=.65
    if p.flow>.78:target-=.32
    if p.flow<.36:target+=.22
    minimum=240 if p.density>.70 else 480
    options=[]
    for slots in partitions(meter,start,end,minimum):
        for rest_index in (-1,*range(len(slots)-1)):
            if rest_index>=0 and (len(slots)<3 or slots[rest_index].duration>PPQ or rest_index==0 and kind=='subject'):continue
            if rest_index>=0 and p.rest<.05:continue
            pattern=tuple(replace(s,rest=True,intent='breath') if i==rest_index else s for i,s in enumerate(slots))
            notes=[s for s in pattern if not s.rest]
            if not notes:continue
            if kind=='arrival' and (pattern[-1].rest or pattern[-1].duration<PPQ):continue
            d=[s.duration/PPQ for s in notes]
            cost=.55*abs(len(notes)-max(1.,target))
            if len(notes)>1:
                cost+=.65 if len(set(d))==1 and kind in ('subject','develop','answer') else 0.
                cost-=.24*min(1.5,max(d)-min(d))
            if kind=='subject' and end-start>=2*PPQ:
                cost+=.55 if len(notes)<2 else 0
            if kind=='arrival':
                cost-=.50*min(2.,d[-1])
            if p.flow>.78:cost+=.15*sum(x<1 for x in d)
            if kind=='answer' and reference:
                ref=[s.duration for s in reference if not s.rest]
                if ref and notes[0].duration==ref[0]:cost-=.25
                if tuple(d)==tuple(x/PPQ for x in ref):cost+=.70
            if rest_index>=0:
                cost+=.55-2.3*p.rest
            cost+=.12*sum(s.offset%PPQ!=0 for s in notes)
            cost+=rng.uniform(0,.45)
            options.append((cost,pattern))
    if not options:raise RuntimeError('no valid rhythmic cell')
    options.sort(key=lambda x:x[0])
    best=options[:min(8,len(options))]
    return rng.choices([p for _,p in best],[math.exp((best[0][0]-c)/.24) for c,_ in best])[0]

def make_motif_plan(bars,meter,intents,boundaries,seed):
    rng=random.Random(seed)
    endmap=dict(boundaries);patterns=[];labels=[]
    pivot=(2 if meter.numerator>=3 else 1)*PPQ
    first=intents[0].rhythm
    subject=cell(meter,0,pivot,first,rng,'subject')
    tail=cell(meter,pivot,meter.ticks,first,rng,'answer',subject)
    contrast=None;phrase=0;start=0
    for i in range(bars):
        p=intents[i].rhythm;pos=i-start
        closing=i in endmap
        if closing:
            opening=cell(meter,0,pivot,p,rng,'answer',subject)
            ending=cell(meter,pivot,meter.ticks,p,rng,'arrival')
            label='cadence'
        elif pos==0 or pos==2:
            # On return preserve exactly the identifying cell unless density
            # changes radically; another cell can become the contrasting subject.
            if phrase%3==1 and pos==0 and contrast is None:
                contrast=cell(meter,0,pivot,p,rng,'develop')
            use_contrast=phrase%3==1 and contrast is not None
            opening=contrast if use_contrast else subject
            if abs(p.density-first.density)>.40:
                opening=cell(meter,0,pivot,p,rng,'develop',subject)
            ending=tail if i==0 else cell(meter,pivot,meter.ticks,p,rng,'answer',tail)
            label='contrast' if use_contrast else 'statement' if i==0 else 'return'
        else:
            opening=cell(meter,0,pivot,p,rng,'develop',subject)
            ending=cell(meter,pivot,meter.ticks,p,rng,'answer',tail)
            label='development'
        pattern=opening+ending
        # Deliberate syncopation on developmental bars, never destroy the
        # subject's repeated opening or the cadence.
        if label=='development':
            c=RhythmComposer(rng.randrange(2**32),meter)
            pattern=c.syncopate(pattern,p)
        patterns.append(pattern);labels.append(label)
        if closing:phrase+=1;start=i+1
    return tuple(patterns),tuple(labels)

def motif_target(seed):
    # An actual interval identity, with an accent/leap followed by motion
    # towards a neighbor. It is a soft proposal, not a fixed tune.
    rng=random.Random(seed^0x3A987)
    direction=rng.choice((-1,1))
    a=rng.choice((2,3,4,5))
    b=rng.choice((1,2,3))
    return (direction*a,-direction*b,direction*rng.choice((1,2,3)))

def rhythm_metrics(patterns):
    notes=[s.duration/PPQ for bar in patterns for s in bar if not s.rest]
    counts=[sum(not s.rest for s in bar) for bar in patterns]
    return dict(attacks=len(notes),distinct_values=sorted(set(notes)),
        subbeat_fraction=round(sum(x<1 for x in notes)/max(1,len(notes)),3),
        held_fraction=round(sum(x>=1.5 for x in notes)/max(1,len(notes)),3),
        rest_count=sum(s.rest for bar in patterns for s in bar),
        uniform_measures=sum(len({s.duration for s in bar if not s.rest})<=1 for bar in patterns),
        distinct_patterns=len({pattern_key(p) for p in patterns}),attacks_per_measure=counts)

def phrase_rank(report,patterns,labels,intents):
    """Rank entire phrases: identity plus local variety, not maximal density.
    Diagnostic cost is a heuristic, not a listener's liking score."""
    r=rhythm_metrics(patterns);ns=report['melody'];steps=[b['pitch']-a['pitch'] for a,b in zip(ns,ns[1:])]
    mean_density=sum(p.rhythm.density for p in intents)/len(intents)
    # Do not punish truly sparse intent or force a fixed rhythmic style.
    c=.14*r['uniform_measures']/len(patterns)+.15*max(0,min(3,len(patterns))-r['distinct_patterns'])
    if mean_density>.30:
        c+=.45*max(0,.12-r['subbeat_fraction'])+.35*max(0,.12-r['held_fraction'])
    c+=.18*max(0,5-(max(n['pitch'] for n in ns)-min(n['pitch'] for n in ns)))
    c+=.65*sum(a*b<0 and abs(a)>=3 and abs(b)>=3 for a,b in zip(steps,steps[1:]))/max(1,len(steps)-1)
    # Compare realized opening intervals on return, allowing transposition.
    motifs={}
    for bar,pat in enumerate(patterns):
        n=[x['pitch'] for x in ns if x['tick']//report['measure_ticks']==bar]
        if len(n)>=2:
            key=tuple((s.duration,s.rest) for s in pat if s.offset<report['motif_pivot'])
            intervals=tuple(b-a for a,b in zip(n[:3],n[1:3]))
            if key in motifs and labels[bar]=='return':
                old=motifs[key]
                c+=.06*sum(abs(a-b) for a,b in zip(old,intervals))/max(1,len(patterns))
            else:motifs.setdefault(key,intervals)
    return c,r
