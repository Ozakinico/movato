"""Measure the upper bound for speculative target verification (no draft model).
The fixed sequence is teacher-forced; it is not a live music generator.
"""
import argparse,json,time,statistics
from pathlib import Path
from models import Anticipatory
from benchmark_backend import trace,compare
def main():
    import torch
    from anticipation.sample import SlotProjection
    p=argparse.ArgumentParser()
    p.add_argument('--precision',choices=('float32','float16'),default='float16')
    p.add_argument('--prefix-events',type=int,default=128)
    p.add_argument('--events',type=int,default=96)
    p.add_argument('--blocks',type=int,nargs='+',default=[1,2,3,6,12])
    p.add_argument('--mlx-fused',action='store_true')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--require-parity',action='store_true')
    p.add_argument('--output',type=Path,default=Path('auditions/verification.json'))
    a=p.parse_args()
    if a.prefix_events<1 or a.events<1 or a.prefix_events+a.events>300 or any(b<1 for b in a.blocks):p.error('invalid trace')
    m=Anticipatory('mlx',offline=a.offline,precision=a.precision,mlx_cache='block',mlx_fused=a.mlx_fused)
    native=m.model;programs=(40,42,48,73,60)
    projection=SlotProjection(native,programs)
    seq=list(trace(a.prefix_events+a.events,programs))[3*a.prefix_events:]
    prefix=seq[0][0][:-1]
    def run(block):
        _,past=native.decode_logits(prefix,None)
        out=[];elapsed=[]
        for pos in range(0,len(seq),block):
            chunk=seq[pos:pos+block]
            ids=[x[-1] for x,_ in chunk]
            rows=[projection.row_ids[s] for _,s in chunk]
            tick=time.perf_counter()
            logits,past=native.verify_tokens(ids,past,rows)
            elapsed.append(time.perf_counter()-tick)
            out.extend(logits)
        return out,elapsed
    with torch.inference_mode():
        run(1)
        reference,rt=run(1)
        result=[]
        for b in sorted(set(a.blocks)):
            run(b) # warm-up for shapes and kernels
            logits,t=run(b)
            q=compare(reference,logits)
            result.append(dict(block=b,tokens=len(logits),seconds=sum(t),tokens_per_second=len(logits)/sum(t),
                speedup=sum(rt)/sum(t),median_batch_ms=1000*statistics.median(t),
                quality={k:v for k,v in q.items() if k!='rows'}))
    report=dict(revision=m.revision,precision=a.precision,prefix_events=a.prefix_events,events=a.events,rows=result,
        limitation='teacher-forced target verification only; excludes draft, acceptance, rejection, cache rollback, guidance, sampling and live I/O')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if a.require_parity and any(x['quality']['max_kl']>.001 or x['quality']['median_top10_overlap']<.9 for x in result):raise SystemExit(1)
if __name__=='__main__':main()
