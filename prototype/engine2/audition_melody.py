"""Melody-only listening experiment, with optional previous-engine A/B.
Each generated phrase spans 4–8 bars. Outputs MIDI, JSON and optional WAV.
No camera, accompaniment, external generation API or reference-song data.
"""
import argparse,json,math
from dataclasses import asdict,replace
from pathlib import Path
from melody_phrase import PhraseComposer,metrics
from audition_adaptive import expression,audition as old_audition
from score_plan import Palette
from midi_io import write_midi
from export_take import render

def partition(bars,preferred):
    if not 4<=preferred<=8 or bars<4:raise ValueError('at least 4 bars; phrase length 4–8')
    out=[]
    while bars:
        n=min(preferred,bars)
        if 0<bars-n<4:n=bars if bars<=8 else bars-4
        if not 4<=n<=8:raise ValueError('cannot partition phrase')
        out.append(n);bars-=n
    return tuple(out)

def generate_proposal(model,program,bpm,bars,seed,p,key,history,clock):
    # Model permits <=30 seconds including context. Long slow phrases
    # are decoded in adjacent blocks; the melody search still spans all bars.
    beat=60/bpm;bar_seconds=4*beat
    block_bars=max(1,min(bars,int(23/bar_seconds)))
    out=[];offset=0.
    for start in range(0,bars,block_bars):
        span=min(block_bars,bars-start)*bar_seconds
        end=clock+offset
        prior=list(history)+[replace(n,start=n.start+clock) for n in out]
        hlen=min(end,6.,29.8-span);cut=end-hlen
        context=tuple(replace(n,start=max(cut,n.start)-cut,duration=min(n.end,end)-max(n.start,cut))
            for n in prior if min(n.end,end)>max(cut,n.start))
        raw=model.generate(span,(seed+start)%2**32,profile='balanced',bpm=bpm,programs=(program,),
            tonal=key,history=context,history_seconds=hlen,register=p.register,articulation=p.articulation,
            tension=p.tension,density=p.density,flow=p.flow,max_events=min(180,30*min(block_bars,bars-start)))
        out.extend(replace(n,start=n.start+offset,duration=min(n.duration,span-n.start))
            for n in raw if n.program==program and 0<=n.start<span)
        offset+=span
    return tuple(out)

def audition(bars,phrase_bars,bpm,seed,curve,program,model=None,candidates=5,ai_candidates=2,mode=None):
    composer=PhraseComposer(seed,program,mode=mode)
    notes=[];trace=[];clock=0.;position=0
    for i,n in enumerate(partition(bars,phrase_bars)):
        v,p=expression(curve,position+n//2,bars,bpm)
        proposals=[]
        if model is not None:
            for j in range(ai_candidates):
                proposals.append(generate_proposal(model,program,bpm,n,seed+1009*i+97*j,p,composer.tonal(),notes,clock))
        # Keep different model runs separate. Combining their simultaneous
        # events creates an artificial polyphony; extract subjects per run.
        chosen,pool=composer.compose(n,bpm,p,tuple(proposals),closing=position+n==bars,candidates=candidates)
        notes.extend(replace(x,start=x.start+clock) for x in chosen.notes)
        trace.append(dict(phrase=i+1,start_bar=position+1,bars=n,shape=chosen.shape,subject=asdict(chosen.subject),
            candidate_scores=[dict(score=c.score,source=c.subject.source,shape=c.shape,metrics=c.diagnostics) for c in pool],
            metrics=chosen.diagnostics,model_notes=sum(len(x) for x in proposals),model_material=chosen.subject.source=='ai',palette=asdict(p)))
        clock+=n*240/bpm;position+=n
    return tuple(notes),trace,composer.tonal()

def controls(notes,trace,bpm,program):
    out=[(0.,program,10,64)]
    for row in trace:
        start=(row['start_bar']-1)*240/bpm
        span=row['bars']*240/bpm
        e=row['palette']['energy']
        # A phrase envelope, no abrupt gain restart per note or per bar.
        for i in range(row['bars']*8):
            x=i/(row['bars']*8)
            value=round(76+21*e+15*math.sin(math.pi*x))
            out.append((start+x*span,program,11,max(1,min(127,value))))
    return tuple(out)

def previous_solo(bars,bpm,seed,curve,program,model):
    ns,trace,key=old_audition(bars,seed,'orchestral',bpm,curve,model)
    span=240/bpm
    lead=[replace(n,program=program) for n in ns if n.program!=128 and
          trace[min(len(trace)-1,int((n.start+1e-7)/span))].get('roles',{}).get(n.program)=='lead']
    # Only the selected foreground, not doubled parts or accompaniment.
    return tuple(lead),trace,key

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bars',type=int,default=12)
    p.add_argument('--phrase-bars',type=int,choices=range(4,9),default=6)
    p.add_argument('--bpm',type=int,default=108)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--curve',choices=('expansive','intimate','rhythmic','suspended'),default='intimate')
    p.add_argument('--program',type=int,choices=range(128),default=40)
    p.add_argument('--mode',choices=('major','minor'))
    p.add_argument('--candidates',type=int,choices=range(2,13),default=5)
    p.add_argument('--ai',action='store_true')
    p.add_argument('--ai-candidates',type=int,choices=(1,2,3),default=2)
    p.add_argument('--previous',action='store_true',help='extract melody from preceding Adaptive composer')
    p.add_argument('--device',choices=('cpu','mps'),default='cpu')
    p.add_argument('--soundfont',type=Path)
    p.add_argument('--output',type=Path,default=Path('auditions/melody'))
    a=p.parse_args()
    if not 4<=a.bars<=64 or not 43<=a.bpm<=210:p.error('bars 4–64, BPM 43–210')
    model=None
    if a.ai:
        from models import Anticipatory
        model=Anticipatory(a.device,cpu_threads=2)
    if a.previous:
        notes,trace,key=previous_solo(a.bars,a.bpm,a.seed,a.curve,a.program,model)
        cc=()
    else:
        notes,trace,key=audition(a.bars,a.phrase_bars,a.bpm,a.seed,a.curve,a.program,model,a.candidates,a.ai_candidates,a.mode)
        cc=controls(notes,trace,a.bpm,a.program)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    mid=a.output.with_suffix('.mid');write_midi(mid,notes,a.bpm,controls=cc)
    m=metrics(notes,a.bpm)
    data=dict(seed=a.seed,bpm=a.bpm,bars=a.bars,program=a.program,curve=a.curve,tonal=key,
        ai=a.ai,previous=a.previous,metrics=m,phrases=trace,notes=[asdict(n) for n in notes],controls=cc)
    path=a.output.with_suffix('.json');path.write_text(json.dumps(data,indent=2),encoding='utf8')
    if a.soundfont:
        data['audio']=render(mid,a.output.with_suffix('.wav'),a.soundfont)
        path.write_text(json.dumps(data,indent=2),encoding='utf8')
    print(json.dumps(m))
    if not a.previous:print('AI material in selected phrases:',sum(x['model_material'] for x in trace),'/',len(trace))
if __name__=='__main__':main()
