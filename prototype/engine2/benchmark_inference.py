"""Real checkpoint benchmark. RTF<1 is necessary, not sufficient for live."""
import argparse,json,statistics,platform
from pathlib import Path
from models import Anticipatory

def run(model,seconds,bpm,programs,seeds):
    results={}
    for fast in (False,True):
        model.generate(.5,1,programs=programs,bpm=bpm,profile='balanced',max_events=12,fast=fast)
    for fast in (False,True):
        rows=[]
        for seed in seeds:
            notes=model.generate(seconds,seed,programs=programs,bpm=bpm,profile='balanced',fast=fast,
                density=.52,flow=.72,tension=.48,tonal=(0,'major'),max_events=256)
            stats=dict(model.last_stats)
            stats.update(seed=seed,notes=len(notes),rtf=stats['seconds']/seconds,
                events_per_second=stats['events']/max(.0001,stats['seconds']))
            rows.append(stats)
        results['restricted' if fast else 'original']=rows
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=("cpu","mps","mlx"),default='cpu')
    p.add_argument('--precision',choices=('float32','float16'),default='float32')
    p.add_argument('--mlx-quant-scope',choices=('all','mlp','attention','head'),default='all')
    p.add_argument('--mlx-fused',action='store_true')
    p.add_argument('--mlx-cache',choices=('concat','block'),default='concat')
    p.add_argument('--bits',type=int,choices=(0,4,8),default=0)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--seconds',type=float,default=4.444444)
    p.add_argument('--bpm',type=int,default=108);p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--programs',type=int,nargs='+',default=[40,42,48,73,60])
    p.add_argument('--offline',action='store_true');p.add_argument('--output',type=Path,default=Path('auditions/benchmark-inference.json'))
    a=p.parse_args();m=Anticipatory(a.device,offline=a.offline,cpu_threads=a.threads,precision=a.precision,bits=a.bits,mlx_cache=a.mlx_cache,mlx_fused=a.mlx_fused,mlx_quant_scope=a.mlx_quant_scope)
    r=run(m,a.seconds,a.bpm,tuple(a.programs),a.seeds)
    summary={k:dict(median_rtf=statistics.median(x['rtf'] for x in v),max_rtf=max(x['rtf'] for x in v),
        median_events_per_second=statistics.median(x['events_per_second'] for x in v),
        complete=sum(x['stop']=='horizon' for x in v)) for k,v in r.items()}
    data=dict(device=a.device,precision=a.precision,bits=a.bits,mlx_cache=a.mlx_cache,mlx_fused=a.mlx_fused,mlx_quant_scope=a.mlx_quant_scope,threads=a.threads,platform=platform.platform(),revision=m.revision,seconds=a.seconds,summary=summary,runs=r)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(data,indent=2))
    print(json.dumps(data))
if __name__=='__main__':main()
