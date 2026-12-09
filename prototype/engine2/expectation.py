"""Contextual tonal expectations. Hand-designed priors, not a trained cognitive model.

The expected next pitch depends on melodic direction, scale-degree tendency,
harmonic function, metrical weight, and remembered motives. Strong obligations
(nonchord resolution, locked input) belong to the score search, not this prior.
"""
import math

def pitch_prior(key,ch,pool,previous=None,previous_step=0,*,structural=False,motif_step=None,arrival=False):
    if not pool:return {}
    weights={}
    tonic=key.tonic
    for q in pool:
        w=0.
        pc=q%12
        if pc in ch.pitches:w+=.70 if structural else .25
        if previous is not None:
            d=q-previous;ad=abs(d)
            w+= {0:.16,1:.65,2:.72,3:.18,4:.04,5:-.35,6:-.75,7:-.78}.get(ad,-2.)
            if abs(previous_step)>=5:
                if d*previous_step<0 and 0<ad<=3:w+=.85
                elif d:w-=.75
            elif previous_step*d>0 and ad<=2:w+=.22
            # Leading tone -> tonic; scale degree 4 -> 3 in tonic context.
            prevpc=previous%12
            if prevpc==(tonic-1)%12:
                if d==1:w+=1.55
                elif structural and ch.degree==1:w-=.85
            if prevpc==(tonic+5)%12 and ch.degree==1 and pc==(tonic+(4 if key.mode=='major' else 3))%12 and -2<=d<0:
                w+=.85
            if motif_step is not None:w-=.16*abs(d-motif_step)
        if arrival and pc==tonic:w+=.65
        weights[q]=w
    peak=max(weights.values());probs={q:math.exp(w-peak) for q,w in weights.items()}
    total=sum(probs.values())
    return {q:v/total for q,v in probs.items()}

def surprise(probability):
    return -math.log2(max(1e-12,probability))

def expectation_cost(prob,novelty,structural=False,arrival=False):
    # Prefer a plausible continuation, but a controlled amount of deviation
    # on weak events. Not a target of maximum predictability or surprise.
    s=surprise(prob)
    target=(.7 if arrival else 1.25 if structural else 1.8)+1.7*novelty
    return .15*s+.085*(s-target)**2

def neural_prior(events,program,bpm):
    """Relative pitch transition evidence from actual decoded monophonic ideas.
    A soft proposal, never a replacement track. No claim of learned weights."""
    counts={};n=0;last=None
    for e in sorted(events,key=lambda x:(x.start,-x.duration,x.pitch)):
        if e.program!=program or e.locked:continue
        if last is not None and e.start-last.start<.20*60/bpm:continue
        if last is not None:
            d=e.pitch-last.pitch
            if abs(d)<=7:counts[d]=counts.get(d,0)+1;n+=1
        last=e
    return {d:(v+1)/(n+15) for d,v in counts.items()} if n else {}
