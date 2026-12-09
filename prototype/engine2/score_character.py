"""Candidate selection at the level of motives and complete phrases."""
from dataclasses import replace
from tonal_score import phrase_boundaries
from expectant_score import compose_expectant
from motif_score import make_motif_plan,motif_target,phrase_rank

def compose_character(bars,bpm,seed,meter,intent,key,program,*,bar_intents=None,model_notes=(),character=.72,candidates=3):
    if not 0<=character<=1 or not 1<=candidates<=6:raise ValueError('invalid character search')
    intents=tuple(bar_intents or (intent,)*bars)
    if len(intents)!=bars:raise ValueError('wrong intent count')
    boundaries=phrase_boundaries(bars)
    pool=[];errors=[]
    for i in range(candidates):
        local_seed=(seed+104729*i)%2**32
        patterns,labels=make_motif_plan(bars,meter,intents,boundaries,local_seed)
        target=motif_target(local_seed)
        try:
            score,report=compose_expectant(bars,bpm,local_seed,meter,intent,key,program,
                model_notes=model_notes,bar_intents=intents,patterns_override=patterns,
                character=character,motif_steps=target)
        except RuntimeError as e:
            errors.append(str(e));continue
        cost,diagnostics=phrase_rank(report,patterns,labels,intents)
        rank=report['selected_cost']*.48+cost
        report.update(character=character,local_seed=local_seed,motif_interval_target=target,
            motif_functions=list(labels),rhythm_metrics=diagnostics,phrase_rank=rank,
            patterns=[[dict(offset=s.offset,duration=s.duration,rest=s.rest,intent=s.intent) for s in bar] for bar in patterns])
        pool.append((rank,score,report))
    if not pool:raise RuntimeError('no valid motif score: '+str(errors))
    _,score,report=min(pool,key=lambda x:x[0])
    report['character_candidates']=[dict(seed=r['local_seed'],rank=rank,rhythm=r['rhythm_metrics']) for rank,_,r in pool]
    report['rejected_candidates']=errors
    return score,report
