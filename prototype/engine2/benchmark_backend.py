"""Fixed-token backend comparison, independent of sampled note density.

The same valid music prefixes are decoded in each backend. Compare the
unmasked legal-slot distribution (not a subjective listening test).
"""
import argparse,json,statistics,time,math,platform
from pathlib import Path
from models import Anticipatory

def trace(events,programs):
    from anticipation.vocab import AUTOREGRESS,TIME_OFFSET,DUR_OFFSET,NOTE_OFFSET
    ids=[AUTOREGRESS]
    for i in range(events):
        for slot,token in enumerate((TIME_OFFSET+i*17,DUR_OFFSET+25+(i%4)*12,
                          NOTE_OFFSET+programs[i%len(programs)]*128+60+i%12)):
            yield list(ids),slot
            ids.append(token)

def run(model,events,programs,prefix_events=0):
    import torch
    from anticipation.sample import SlotProjection,CachedDecoder
    out=[];timings=[]
    with torch.inference_mode():
        p=SlotProjection(model.model,programs)
        for _ in range(2):
            d=CachedDecoder(model.model,p)
            for ids,slot in trace(3,programs):
                d.logits(ids,slot,compact=True).float().cpu()
        d=CachedDecoder(model.model,p)
        sequence=list(trace(events+prefix_events,programs))
        if prefix_events:
            ids,slot=sequence[prefix_events*3-1]
            d.logits(ids,slot,compact=True).float().cpu()
        for ids,slot in sequence[prefix_events*3:]:
            tick=time.perf_counter()
            z=d.logits(ids,slot,compact=True).float().cpu()
            timings.append(time.perf_counter()-tick)
            out.append(z)
    return out,timings

def compare(reference,candidate):
    import torch
    if len(reference)!=len(candidate):raise ValueError("trace length mismatch")
    rows=[]
    for a,b in zip(reference,candidate):
        if a.shape!=b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("invalid logits")
        la,lb=a.log_softmax(-1),b.log_softmax(-1)
        kl=max(0.,float((la.exp()*(la-lb)).sum()))
        k=min(10,len(a))
        overlap=len(set(a.topk(k).indices.tolist())&set(b.topk(k).indices.tolist()))/k
        rows.append(dict(kl=kl,top10_overlap=overlap,max_abs_logit=float((a-b).abs().max())))
    return dict(median_kl=statistics.median(x['kl'] for x in rows),max_kl=max(x['kl'] for x in rows),
                median_top10_overlap=statistics.median(x['top10_overlap'] for x in rows),rows=rows)

def timing(t):
    return dict(tokens=len(t),seconds=sum(t),tokens_per_second=len(t)/sum(t),
                median_token_ms=1000*statistics.median(t),p95_token_ms=1000*sorted(t)[math.ceil(.95*len(t))-1])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=('cpu','mps','mlx'),required=True)
    p.add_argument('--precision',choices=('float32','float16'),default='float32')
    p.add_argument('--mlx-quant-scope',choices=('all','mlp','attention','head'),default='all')
    p.add_argument('--mlx-fused',action='store_true')
    p.add_argument('--mlx-cache',choices=('concat','block'),default='concat')
    p.add_argument('--bits',type=int,choices=(0,4,8),default=0)
    p.add_argument('--events',type=int,default=32);p.add_argument('--prefix-events',type=int,default=0);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--offline',action='store_true');p.add_argument('--require-parity',action='store_true')
    p.add_argument('--reference-attention',choices=('eager','sdpa'),default='eager',help='sdpa is legacy diagnostic only')
    p.add_argument('--output',type=Path,default=Path('auditions/backend.json'))
    a=p.parse_args()
    if not 1<=a.events<=300 or a.prefix_events<0 or a.events+a.prefix_events>300:p.error('total events must be 1–300')
    programs=(40,42,48,73,60)
    ref=Anticipatory('cpu',offline=a.offline,cpu_threads=a.threads,attention_impl=a.reference_attention)
    reference,rt=run(ref,a.events,programs,a.prefix_events)
    revision=ref.revision
    del ref
    candidate=Anticipatory(a.device,offline=a.offline,cpu_threads=a.threads,precision=a.precision,bits=a.bits,mlx_cache=a.mlx_cache,mlx_fused=a.mlx_fused,mlx_quant_scope=a.mlx_quant_scope)
    logits,ct=run(candidate,a.events,programs,a.prefix_events)
    quality=compare(reference,logits)
    result=dict(device=a.device,precision=a.precision,bits=a.bits,mlx_cache=a.mlx_cache,mlx_fused=a.mlx_fused,mlx_quant_scope=a.mlx_quant_scope,revision=revision,platform=platform.platform(),
                prefix_events=a.prefix_events,reference_attention=a.reference_attention,reference=timing(rt),candidate=timing(ct),speedup=sum(rt)/sum(ct),quality=quality,
                limitation='fixed legal-slot logits; no subjective musical quality or live I/O measurement')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({**result,'quality':{k:v for k,v in quality.items() if k!='rows'}}))
    if a.require_parity and (a.reference_attention!='eager' or quality['max_kl']>.001 or quality['median_top10_overlap']<.9):raise SystemExit(1)

if __name__=='__main__':main()
