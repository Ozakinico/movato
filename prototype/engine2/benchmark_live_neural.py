"""Real-model sustained deadline benchmark, no camera/audio callback.

Uses the same worker, forecast, strict target and bridge as --neural-live.
The first phrase is a warm-up buffer; every subsequent phrase has only the
preceding phrase's duration minus audio scheduling margin. Logical transport
advances without sleeping; measured inference deadlines use monotonic time.
"""
import argparse,json,time,statistics,math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from live_plan import Planner
from live_controls import Intent
from live_neural import generate_live,bridge
from models import Anticipatory

def note_metrics(notes,seconds):
    """Describe scheduled musical material without changing it."""
    durations=[n.duration for n in notes]
    programs=Counter(str(n.program) for n in notes)
    onsets=Counter(round(n.start*100) for n in notes)
    return dict(notes=len(notes),notes_per_second=len(notes)/seconds if seconds else None,
        median_duration_seconds=statistics.median(durations) if durations else None,
        short_notes_under_50ms=sum(round(d*100)<5 for d in durations),
        unique_onsets=len(onsets),max_simultaneous_onsets=max(onsets.values(),default=0),
        notes_by_program=dict(programs))

def benchmark(model,bpm=108,bars=2,windows=6,seed=42,programs=(40,42,48,73,60),margin=.32,history_mode='rolling',context_mode='rolling',balance=0.,include_notes=False,role_mix=0.,phrase_shape=0.,speculative=False):
    if windows<1 or not 43<=bpm<=210 or not 0<margin<bars*240/bpm:raise ValueError('invalid benchmark configuration')
    if not 0<=role_mix<=1 or not 0<=phrase_shape<=4:raise ValueError('invalid adaptive guide')
    if not 0<=balance<=4:raise ValueError('invalid role balance')
    if history_mode not in ('rolling','frozen','empty'):raise ValueError('invalid history mode')
    v=Intent(bpm,energy=.5,density=.52,flow=.72)
    p=Planner(bars);duration=p.duration(v)
    p.begin(0.)
    warm=p.request(v,forecast=True)
    notes,stats=generate_live(model,warm,seed,programs,time.monotonic()+30.,context_mode=context_mode,balance=balance,role_mix=role_mix,phrase_shape=phrase_shape,speculative=speculative)
    if not p.complete(warm,notes):raise RuntimeError('warmup did not produce a complete phrase')
    p.take(-margin,v,lambda *_:(),lookahead=margin)
    frozen=None
    rows=[]
    for i in range(windows):
        # Exercise modest performance changes; no predicted direct human input.
        v=Intent(bpm,energy=.48+.06*(i%3),density=.48+.08*(i%3),flow=.72-.06*(i%3))
        target=p.boundary
        req=p.request(v,forecast=True,now=target-duration)
        if frozen is None:frozen=(req.history,req.history_seconds)
        # Diagnostic only: preserve seeds and intent, vary just the history policy.
        # Non-rolling runs are not an actual continued performance.
        if history_mode!='rolling':
            h,hsecs=frozen if history_mode=='frozen' else ((),0.)
            req=replace(req,history=h,history_seconds=hsecs)
            p.pending=req
        deadline=time.monotonic()+duration-margin
        ns,diag=generate_live(model,req,(seed+i+1)%2**32,programs,deadline,context_mode=context_mode,balance=balance,role_mix=role_mix,phrase_shape=phrase_shape,speculative=speculative)
        accepted=p.complete(req,ns)
        previous=p.current
        phr=p.take(target-margin,v,lambda intent,n:bridge(previous,intent,n,programs),lookahead=margin)
        rows.append(dict(index=i+1,source=phr.source if phr.source=='model' else 'bridge',
            accepted=accepted,scheduled_notes=len(phr.notes),history=note_metrics(req.history,req.history_seconds),generated=note_metrics(ns,req.seconds) if accepted else None,scheduled=note_metrics(phr.notes,phr.seconds),**diag))
        if include_notes:
            rows[-1]['notes']=[dict(start=n.start,duration=n.duration,pitch=n.pitch,program=n.program,velocity=n.velocity) for n in phr.notes]
    rtf=sorted(x['rtf'] for x in rows)
    event_count=sum(x.get('events',0) for x in rows)
    calls=sum(x.get('forward_calls',0) for x in rows)
    elapsed=sum(x.get('seconds',0.) for x in rows)
    forward=sum(x.get('forward_host_seconds',0.) for x in rows)
    return dict(worker_median_rtf=statistics.median(x['worker_seconds']/duration for x in rows),speculative=speculative,draft_attempts=sum(x.get('draft_attempts',0) for x in rows),draft_accepted=sum(x.get('draft_accepted',0) for x in rows),context_mode=context_mode,role_balance=balance,role_mix=role_mix,phrase_shape=phrase_shape,history_mode=history_mode,total_generated_events=event_count,total_forward_calls=calls,events_per_second=event_count/elapsed if elapsed else None,forward_calls_per_second=calls/elapsed if elapsed else None,mean_forward_ms=1000*forward/calls if calls else None,p95_rtf=rtf[math.ceil(.95*len(rtf))-1],median_seconds=statistics.median(x['seconds'] for x in rows),deadline_fraction=sum(x['deadline_met'] for x in rows)/windows,bpm=bpm,bars=bars,phrase_seconds=duration,deadline_seconds=duration-margin,
        windows=windows,ai_windows=p.model_phrases-1,bridge_windows=p.fallback_phrases,
        ai_fraction=(p.model_phrases-1)/windows,median_rtf=statistics.median(x['rtf'] for x in rows),
        max_rtf=max(x['rtf'] for x in rows),rows=rows,
        limitation='logical transport, no camera/audio load, warmup excluded')

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=("cpu","mps","mlx"),default='cpu')
    p.add_argument('--precision',choices=('float32','float16'),default='float32')
    p.add_argument('--mlx-quant-scope',choices=('all','mlp','attention','head'),default='all')
    p.add_argument('--mlx-fused',action='store_true')
    p.add_argument('--mlx-cache',choices=('concat','block'),default='concat')
    p.add_argument('--bits',type=int,choices=(0,4,8),default=0)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--bpm',type=int,default=108)
    p.add_argument('--bars',type=int,choices=(1,2,4),default=2);p.add_argument('--windows',type=int,default=6)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--margin',type=float,default=.32)
    p.add_argument('--offline',action='store_true');p.add_argument('--output',type=Path,default=Path('auditions/benchmark-live-neural.json'))
    p.add_argument('--history-mode',choices=('rolling','frozen','empty'),default='rolling',help='diagnostic ablation; only rolling represents real continuation')
    p.add_argument('--context-mode',choices=('rolling','sketch'),default='rolling')
    p.add_argument('--role-balance',type=float,default=0.)
    p.add_argument('--role-mix',type=float,default=0.)
    p.add_argument('--phrase-shape',type=float,default=0.)
    p.add_argument('--speculative-duration',action='store_true')
    p.add_argument('--include-notes',action='store_true',help='save scheduled notes for listening tests')
    p.add_argument('--require-target',action='store_true',help='fail if RTF > .3, AI fraction < .99, or fewer than 100 windows')
    a=p.parse_args()
    if a.speculative_duration and (a.device!='mlx' or a.mlx_cache!='block'):p.error('speculation requires MLX block cache')
    if a.require_target and a.history_mode!='rolling':p.error('target verification requires rolling history')
    m=Anticipatory(a.device,offline=a.offline,cpu_threads=a.threads,precision=a.precision,bits=a.bits,mlx_cache=a.mlx_cache,mlx_fused=a.mlx_fused,mlx_quant_scope=a.mlx_quant_scope)
    r=benchmark(m,a.bpm,a.bars,a.windows,a.seed,margin=a.margin,history_mode=a.history_mode,context_mode=a.context_mode,balance=a.role_balance,include_notes=a.include_notes,role_mix=a.role_mix,phrase_shape=a.phrase_shape,speculative=a.speculative_duration)
    r.update(seed=a.seed,device=a.device,precision=a.precision,bits=a.bits,mlx_cache=a.mlx_cache,mlx_fused=a.mlx_fused,mlx_quant_scope=a.mlx_quant_scope,threads=a.threads,revision=m.revision)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2))
    print(json.dumps({**r,'rows':[{k:v for k,v in x.items() if k!='notes'} for x in r['rows']]}))
    if a.require_target and (a.windows<100 or r['median_rtf']>.3 or r['worker_median_rtf']>.3 or r['ai_fraction']<.99):raise SystemExit(1)
if __name__=='__main__':main()
