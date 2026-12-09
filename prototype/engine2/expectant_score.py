"""Score-native tonal composition v2: rhythmic motifs, contextual expectation,
variable harmonic rhythm and bounded deliberate deviations.

The older tonal_score study remains unchanged for exact A/B comparisons.
"""
from dataclasses import dataclass,asdict,replace
import math,random
from score_core import Score,Voice,Symbol,Tempo,TempoMap,PPQ,sounding,rest_span,tied_note
from metrical_rhythm import RhythmComposer,RhythmIntent,pattern_key,slot_symbols,legal_value
from tonal_score import Key,chord,phrase_boundaries,harmony_candidates,attacks_for,choose_voicing
from expectation import pitch_prior,surprise,expectation_cost,neural_prior
from score_voiceleading import choose_voice_path

@dataclass(frozen=True)
class MusicalIntent:
    rhythm:RhythmIntent=RhythmIntent()
    novelty:float=.30
    tension:float=.45
    depth:float=.55
    drive:float=.45
    energy:float=.50
    def __post_init__(self):
        if any(not math.isfinite(x) or not 0<=x<=1 for x in (self.novelty,self.tension,self.depth,self.drive,self.energy)):
            raise ValueError('expression must be 0–1')

@dataclass(frozen=True)
class HarmonicSpan:
    start:int
    end:int
    chord:object

def related_patterns(bars,meter,intent,boundaries,seed,bar_intents=None):
    c=RhythmComposer(seed,meter)
    ends={b for b,_ in boundaries};patterns=[];memory=None
    original_density=None
    for bar in range(bars):
        local=bar_intents[bar] if bar_intents is not None else intent
        p=local.rhythm
        if memory is None:memory=c.candidate(p);original_density=p.density
        pos=bar-max((b+1 for b in ends if b<bar),default=0)
        if bar in ends:
            s=c.candidate(p,True,reference=memory)
        elif (pos==0 or pos==2 and local.novelty<.65) and abs(p.density-original_density)<.28:
            s=memory
        else:
            s=c.candidate(p,reference=memory)
        if bar not in ends:s=c.syncopate(s,p)
        patterns.append(s)
    return tuple(patterns)

def harmony_variants(key,meter,patterns,boundaries,seed,intent,bar_intents=None):
    """Keep harmonic rhythm explicit. Split only at an existing written boundary
    (no accidental cutting of a melody note); cadence measures stay intact."""
    rng=random.Random(seed^0x83B5)
    ends={b for b,_ in boundaries};out=[]
    for cost,base in harmony_candidates(key,len(patterns),boundaries,seed,limit=5):
        plain=tuple(HarmonicSpan(i*meter.ticks,(i+1)*meter.ticks,c) for i,c in enumerate(base))
        out.append((cost,plain))
        split=[]
        for i,(pat,ch) in enumerate(zip(patterns,base)):
            start=i*meter.ticks;end=start+meter.ticks
            # 4/4 beat 3; 3/4 beat 3; 2/4 beat 2. Preserve cadential V-I.
            pivot=(2 if meter.numerator>=3 else 1)*PPQ
            can=(i not in ends and i+1 not in ends and i+1<len(base) and
                any(s.offset==pivot for s in pat))
            local=bar_intents[i] if bar_intents is not None else intent
            if can and rng.random()<.22+.48*local.tension:
                following=base[i+1]
                opts=[chord(key,d) for d in (1,2,4,5,6) if d!=ch.degree]
                # Approach the next chord by function or common tones, not
                # random chord substitution.
                def rank(x):
                    return (1.0 if (x.function,following.function) in (('T','P'),('P','D'),('D','T')) else 0.)+.24*len(set(x.pitches)&set(ch.pitches))+.15*rng.random()
                alt=max(opts,key=rank)
                split.extend((HarmonicSpan(start,start+pivot,ch),HarmonicSpan(start+pivot,end,alt)))
            else:split.append(HarmonicSpan(start,end,ch))
        if tuple(split)!=plain:out.append((cost+.12,tuple(split)))
    return tuple(out)

def at(spans,tick):
    return next(s for s in spans if s.start<=tick<s.end)

def line_search(key,meter,patterns,spans,boundaries,intent,seed,neural=None,previous=None,bar_intents=None,character=0.,motif_steps=()):
    attacks=attacks_for(patterns,meter,boundaries)
    rng=random.Random(seed);center=68+rng.choice((-2,0,2))
    if previous is not None:center=round(.72*center+.28*previous)
    pool=tuple(range(center-9,center+10))
    starts=[a.bar*meter.ticks+a.slot.offset for a in attacks]
    groups={}
    for j,a in enumerate(attacks):groups.setdefault(a.bar,[]).append(j)
    positions={j:k for ids in groups.values() for k,j in enumerate(ids)}
    ends={b:c for b,c in boundaries}
    pivot=(2 if meter.numerator>=3 else 1)*PPQ
    opening_keys=[pattern_key(tuple(s for s in pat if s.offset<pivot)) for pat in patterns]
    states=[(0.,(),False,0,())]
    for i,a in enumerate(attacks):
        local=bar_intents[a.bar] if bar_intents is not None else intent
        t=starts[i];span=at(spans,t);ch=span.chord
        structural=a.structural or t==span.start
        allowed=set(ch.pitches)
        if a.cadence=='authentic':allowed={key.tonic}
        if a.cadence=='half':allowed={ch.pitches[0],ch.pitches[2]}
        options=[q for q in pool if q%12 in allowed or (not structural and q%12 in key.scale)]
        startbar=max((b+1 for b in ends if b<a.bar),default=0)
        endbar=next(b for b in ends if b>=a.bar)
        progress=(a.bar-startbar+a.slot.offset/meter.ticks)/(endbar-startbar+1)
        target=center+3.5*math.sin(math.pi*progress)*(1 if seed%2 else -1)
        if character:
            # Stronger phrase contour: distinct peak timing and register arc,
            # with arrival returning towards the central register.
            peak=.46+.18*((seed%7)/6)
            arc=progress/peak if progress<=peak else (1-progress)/(1-peak)
            target=center+(1 if (startbar//4+seed)%3 else -1)*(2.5+4*character)*max(0,arc)
        if a.cadence:target=center
        next_states={}
        for cost,seq,pending,old_step,log in states:
            prev=seq[-1] if seq else previous
            motif=None;pos=positions[i]
            # Preserve realised melodic intervals in the same rhythmic cell
            # on return, and at phrase openings. Answer endings stay flexible.
            refs=[b for b in range(a.bar-1,-1,-1) if pattern_key(patterns[b])==pattern_key(patterns[a.bar])]
            if refs and pos>0:
                ref=groups[refs[0]]
                if pos<len(ref):motif=seq[ref[pos]]-seq[ref[pos-1]]
            if character and a.slot.offset<pivot and pos>0:
                refs=[b for b in range(a.bar-1,-1,-1) if opening_keys[b]==opening_keys[a.bar]]
                if refs:
                    ref=groups[refs[-1]]
                    if pos<len(ref):motif=seq[ref[pos]]-seq[ref[pos-1]]
                elif motif_steps and pos<=len(motif_steps):
                    motif=motif_steps[pos-1]
            prior=pitch_prior(key,ch,options,prev,old_step,structural=structural,motif_step=motif,arrival=bool(a.cadence))
            for q in options:
                d=0 if prev is None else q-prev;ad=abs(d)
                nc=q%12 not in ch.pitches
                if prev is not None and ad>7:continue
                if a.cadence and q%12 not in allowed:continue
                if nc:
                    # Dissonant passing/neighbor tones only on weak short notes,
                    # with real contiguous preparation and resolution.
                    if structural or a.slot.duration>=PPQ or not seq or pending or not 0<ad<=2 or i+1>=len(attacks):continue
                    if starts[i-1]+attacks[i-1].slot.duration!=t or starts[i+1]!=t+a.slot.duration:continue
                    if at(spans,starts[i-1])!=span or at(spans,starts[i+1])!=span:continue
                if pending and (nc or not 0<ad<=2):continue
                if seq and len(seq)>=3 and q==seq[-1]==seq[-2]==seq[-3]:continue
                pen=expectation_cost(prior[q],local.novelty,structural,bool(a.cadence))
                pen+=.10*abs(q-target)+.09*ad
                if ad>=5:pen+=.55
                if seq and abs(old_step)>=5 and (d*old_step>=0 or ad>3):pen+=.8
                if len(seq)>=2 and q==seq[-2] and d:pen+=.36
                if seq and d==0:pen+=.20
                if motif is not None:pen+=(.18+.38*character)*abs(d-motif)
                if character and prev is not None and structural and 3<=ad<=5 and abs(old_step)<=2:
                    pen-=.34*character
                if character and prev is not None and a.slot.duration>=PPQ*1.5 and d==0:
                    pen+=.45*character
                if neural and prev is not None:pen-=.28*math.log1p(20*neural.get(d,0.))
                if a.cadence=='authentic' and prev is not None and prev%12==(key.tonic-1)%12 and d==1:pen-=.9
                item=(cost+pen,seq+(q,),nc,d,log+((round(surprise(prior[q]),3),motif),))
                k=(q,nc,(d>0)-(d<0),ad>=5,seq[-1] if seq else -1)
                if k not in next_states or item[0]<next_states[k][0]:next_states[k]=item
        if not next_states:return None
        states=sorted(next_states.values(),key=lambda x:(x[0],x[1]))[:32]
    def rank(x):
        seq=x[1]
        return x[0]/len(seq)+.16*max(0,5-(max(seq)-min(seq)))+.20*max(0,4-len(set(seq)))
    best=min((x for x in states if not x[2]),key=rank,default=None)
    return (rank(best),best[1],best[4]) if best else None

def compose_expectant(bars,bpm,seed,meter,intent,key=Key(),program=0,*,model_notes=(),previous=None,closing=True,bar_intents=None,patterns_override=None,character=0.,motif_steps=()):
    if not 2<=bars<=64:raise ValueError('expectant study needs 2–64 measures')
    if bar_intents is not None:
        bar_intents=tuple(bar_intents)
        if len(bar_intents)!=bars:raise ValueError('one expression intent per measure required')
    boundaries=phrase_boundaries(bars)
    if not closing:boundaries=boundaries[:-1]+((bars-1,'half'),)
    patterns=tuple(patterns_override) if patterns_override is not None else related_patterns(bars,meter,intent,boundaries,seed,bar_intents)
    if len(patterns)!=bars:raise ValueError('wrong pattern count')
    prior=neural_prior(model_notes,program,bpm)
    candidates=[]
    for hcost,spans in harmony_variants(key,meter,patterns,boundaries,seed,intent,bar_intents):
        result=line_search(key,meter,patterns,spans,boundaries,intent,seed,prior,previous,bar_intents,character,motif_steps)
        if result:
            cost,pitches,details=result
            harmony_cost=.19*hcost/bars
            if character:
                changes=sum(a.chord.degree!=b.chord.degree for a,b in zip(spans,spans[1:]))
                functions=sum((a.chord.function,b.chord.function) in (('T','P'),('P','D'),('D','T')) for a,b in zip(spans,spans[1:]))
                harmony_cost+=character*(.12*abs(changes/bars-(.70+.50*intent.tension))-.09*functions/bars)
            candidates.append((cost+harmony_cost,spans,pitches,details))
    if not candidates:raise RuntimeError('no valid expectation score')
    selected_cost,spans,pitches,details=min(candidates,key=lambda x:x[0])
    # AI evidence is counted as influential only if selected pitches differ
    # from the same candidate search without the model prior.
    model_influence=False
    if prior:
        _,plain=compose_expectant(bars,bpm,seed,meter,intent,key,program,previous=previous,closing=closing,bar_intents=bar_intents,patterns_override=patterns_override,character=character,motif_steps=motif_steps)
        model_influence=tuple(pitches)!=tuple(x['pitch'] for x in plain['melody'])
    symbols=[];info=[];ix=0
    for bar,pat in enumerate(patterns):
        local=bar_intents[bar] if bar_intents is not None else intent
        for s in pat:
            t=bar*meter.ticks+s.offset;ch=at(spans,t).chord
            q=None if s.rest else pitches[ix]
            role='rest'
            if q is not None:
                role='chord_tone' if q%12 in ch.pitches else 'neighbor' if pitches[ix-1]==pitches[ix+1] else 'passing'
                bits,motif=details[ix]
                info.append(dict(tick=t,pitch=q,role=role,expectation_bits=bits,motif_step=motif,chord=ch.label))
                ix+=1
            art='legato' if local.rhythm.flow>.65 else 'normal' if local.rhythm.flow>.4 else 'staccato'
            symbols.extend(slot_symbols(t,s,q,meter,round(59+14*local.energy+4*meter.weight(s.offset)+(4 if s.intent=='syncopation' else 0)),art,role))
    melody=Voice('melody',program,tuple(symbols))
    parts=[[],[],[]]
    voicings=choose_voice_path(spans,melody,key,{b for b,_ in boundaries},meter)
    for span,voicing in zip(spans,voicings):
        for j,q in enumerate(voicing):
            parts[j].extend(tied_note(span.start,span.end-span.start,q,meter,velocity=58 if j==0 else 48,
                articulation='tenuto',role='bass' if j==0 else 'inner'))
    voices=(melody,Voice('bass',0,tuple(parts[0])),Voice('inner 1',0,tuple(parts[1])),Voice('inner 2',0,tuple(parts[2])))
    score=Score(meter,TempoMap((Tempo(0,bpm),)),bars,voices,key.name,key.mode)
    report=dict(phrases=[dict(end_measure=b+1,cadence=c) for b,c in boundaries],
        harmony=[dict(start=s.start,end=s.end,bass_pitch=v[0],voicing=v,**asdict(s.chord)) for s,v in zip(spans,voicings)],
        melody=info,candidates=len(candidates),selected_cost=selected_cost,measure_ticks=meter.ticks,motif_pivot=(2 if meter.numerator>=3 else 1)*PPQ,model_proposal_notes=len(model_notes),
        model_interval_prior=prior,model_changed_selected_melody=model_influence,
        bar_intents=[asdict(x) for x in (bar_intents or (intent,)*bars)],
        expectation_model='hand-designed contextual prior, not measured listener expectation')
    return score,report
