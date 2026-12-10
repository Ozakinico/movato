"""One-command reproducible experiment matrix; isolated processes per trial.

Does not treat an ablation or audition as proof of realtime performance.
Outputs raw JSON, MIDI listening samples, and a compact aggregate report.
"""
import argparse, json, math, random, statistics, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path

def write_midi(result,path,ai_only=False):
    import mido
    midi=mido.MidiFile(ticks_per_beat=480)
    bpm=result['bpm'];tempo=mido.bpm2tempo(bpm)
    conductor=midi.add_track();conductor.append(mido.MetaMessage('set_tempo',tempo=tempo))
    events=defaultdict(list)
    seconds=result['phrase_seconds']
    for row in result['rows']:
        if ai_only and row['source']!='model':continue
        for n in row.get('notes',[]):
            if n['program']>=128:continue
            start=round(((row['index']-1)*seconds+n['start'])*bpm/60*480)
            end=max(start+1,round(((row['index']-1)*seconds+n['start']+n['duration'])*bpm/60*480))
            events[n['program']].extend(((start,1,n),(end,0,n)))
    for channel,(program,items) in zip((i for i in range(16) if i!=9),sorted(events.items())):
        track=midi.add_track(str(program))
        track.append(mido.Message('program_change',channel=channel,program=program))
        last=0
        for tick,on,n in sorted(items,key=lambda x:(x[0],x[1],x[2]['pitch'])):
            track.append(mido.Message('note_on' if on else 'note_off',channel=channel,note=n['pitch'],
                         velocity=n['velocity'] if on else 0,time=tick-last))
            last=tick
    midi.save(str(path))

def summarize_run(r):
    accepted=[x for x in r['rows'] if x['source']=='model']
    counts=Counter()
    for x in accepted:counts.update(x['scheduled']['notes_by_program'])
    total=sum(counts.values())
    return dict(seed=r.get('seed'),windows=r['windows'],ai_windows=r['ai_windows'],
        ai_fraction=r['ai_fraction'],median_rtf=r['median_rtf'],p95_rtf=r['p95_rtf'],
        rtf=[x['rtf'] for x in r['rows']],forward_calls_per_second=r['forward_calls_per_second'],
        min_margin=min(x['deadline_margin_seconds'] for x in r['rows']),
        worker_median_rtf=r.get('worker_median_rtf'),
        draft_attempts=r.get('draft_attempts',0),draft_accepted=r.get('draft_accepted',0),
        failed_windows=[dict(index=x['index'],stop=x.get('stop'),deadline_met=x.get('deadline_met'),accepted=x.get('accepted'),
                             margin=x.get('deadline_margin_seconds'),events=x.get('events'),rtf=x.get('rtf'))
                        for x in r['rows'] if x['source']!='model'],
        mean_conditioning_notes=statistics.mean(x['conditioning']['notes'] for x in r['rows']),
        generated_notes=total,programs=dict(counts),dominant_share=max(counts.values(),default=0)/total if total else None,
        single_program_fraction=sum(len(x['scheduled']['notes_by_program'])==1 for x in accepted)/len(accepted) if accepted else None,
        short_note_fraction=sum(x['scheduled']['short_notes_under_50ms'] for x in accepted)/total if total else None)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--windows',type=int,default=12)
    p.add_argument('--bpm',type=int,default=108)
    p.add_argument('--output',type=Path,default=Path('auditions/research-suite'))
    p.add_argument('--offline',action='store_true')
    p.add_argument('--v2',action='store_true',help='adaptive ensemble, phrase shaping, selective INT8 and duration speculation')
    p.add_argument('--long',action='store_true',help='run 100-window trial on the best experimental candidate after short trials')
    p.add_argument('--skip-parity',action='store_true')
    a=p.parse_args()
    if a.windows<1 or len(set(a.seeds))!=len(a.seeds):p.error('positive windows and distinct seeds required')
    if a.long and a.skip_parity:p.error('--long requires parity verification')
    a.output.mkdir(parents=True,exist_ok=True)
    base=['--device','mlx','--precision','float16','--mlx-cache','block']
    if a.offline:base+=['--offline']
    configs={'baseline':[], 'sketch':['--context-mode','sketch'],
             'balance':['--role-balance','2'], 'combined':['--context-mode','sketch','--role-balance','2'],
             'combined-fused':['--context-mode','sketch','--role-balance','2','--mlx-fused']}
    if a.v2:
        combined=['--context-mode','sketch','--role-balance','2']
        adaptive=combined+['--role-mix','.4','--phrase-shape','2']
        configs={'combined-fused':combined+['--mlx-fused'],
                 'adaptive-mix':combined+['--role-mix','.4'],
                 'adaptive-shape':combined+['--phrase-shape','2'],
                 'adaptive':adaptive, 'adaptive-fused':adaptive+['--mlx-fused'],
                 'adaptive-spec':adaptive+['--speculative-duration']}
    report={'runs':{},'parity':{},'aggregate':{},'errors':[],'version':2 if a.v2 else 1}
    required=lambda name: 'fp16-fused' if name.endswith('-fused') else ('int8-'+name.split('-int8-')[1] if '-int8-' in name else 'fp16')
    def save():
        (a.output/'summary.json').write_text(json.dumps(report,indent=2))
    def execute(name,script,args):
        path=a.output/(name+'.json')
        # Do not accept stale output from an earlier run.
        path.unlink(missing_ok=True)
        cmd=[sys.executable,script,*args,'--output',str(path)]
        print('RUN',name,flush=True)
        started=time.monotonic()
        with (a.output/(name+'.log')).open('w') as log:
            proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        if not path.exists():
            report['errors'].append({'name':name,'returncode':proc.returncode})
            save();return None,proc.returncode
        result=json.loads(path.read_text())
        result['wall_seconds']=time.monotonic()-started
        if proc.returncode:report['errors'].append({'name':name,'returncode':proc.returncode})
        return result,proc.returncode
    parity_ok=set()
    if not a.skip_parity:
        parity_configs=[('fp16',[]),('fp16-fused',['--mlx-fused']),('int8',['--bits','8']),('int4',['--bits','4'])]
        if a.v2:
            parity_configs += [('int8-'+scope,['--bits','8','--mlx-quant-scope',scope]) for scope in ('mlp','attention','head')]
        for label,args in parity_configs:
            r,rc=execute('parity-'+label,'benchmark_backend.py',base+args+['--prefix-events','128','--events','96','--require-parity'])
            if r:
                report['parity'][label]={'returncode':rc,'candidate':r['candidate'],'quality':{k:v for k,v in r['quality'].items() if k!='rows'}}
                if rc==0:parity_ok.add(label)
            save()
    if a.v2 and not a.skip_parity and 'fp16' in parity_ok:
        r,rc=execute('parity-verify2','benchmark_verification.py',['--blocks','1','2','--require-parity']+(['--offline'] if a.offline else []))
        if r:report['parity']['verify2']={'returncode':rc,'rows':r['rows']}
        if rc==0:parity_ok.add('verify2')
        save()
    if a.v2:
        if not a.skip_parity and 'verify2' not in parity_ok:configs.pop('adaptive-spec',None)
        for scope in ('mlp','attention','head'):
            if 'int8-'+scope in parity_ok:
                configs['adaptive-int8-'+scope]=adaptive+['--bits','8','--mlx-quant-scope',scope]
    for seed in a.seeds:
        order=list(configs);random.Random(seed).shuffle(order)
        for name in order:
            if not a.skip_parity and required(name) not in parity_ok:continue
            label=f'{name}-{seed}'
            r,rc=execute(label,'benchmark_live_neural.py',base+configs[name]+['--bpm',str(a.bpm),'--seed',str(seed),'--windows',str(a.windows),'--include-notes'])
            if r and rc==0:
                r['seed']=seed
                report['runs'][label]={'config':name,**summarize_run(r)}
                write_midi(r,a.output/(label+'.mid'))
            save()
    for name in configs:
        runs=[r for r in report['runs'].values() if r['config']==name]
        if not runs:continue
        rtfs=[v for r in runs for v in r['rtf']]
        counts=Counter()
        for r in runs:counts.update(r['programs'])
        total=sum(counts.values())
        report['aggregate'][name]=dict(seeds=len(runs),windows=len(rtfs),
            ai_fraction=sum(r['ai_windows'] for r in runs)/len(rtfs),median_rtf=statistics.median(rtfs),
            p95_rtf=sorted(rtfs)[math.ceil(.95*len(rtfs))-1],dominant_share=max(counts.values(),default=0)/total if total else None,
            programs=dict(counts),mean_conditioning_notes=statistics.mean(r['mean_conditioning_notes'] for r in runs),
            min_margin=min(r['min_margin'] for r in runs),
            worst_seed_dominant_share=max((r['dominant_share'] if r['dominant_share'] is not None else 1.) for r in runs),
            worst_seed_single_program_fraction=max((r['single_program_fraction'] if r['single_program_fraction'] is not None else 1.) for r in runs),
            worst_seed_short_note_fraction=max((r['short_note_fraction'] if r['short_note_fraction'] is not None else 1.) for r in runs),
            draft_attempts=sum(r['draft_attempts'] for r in runs),draft_accepted=sum(r['draft_accepted'] for r in runs))
    save()
    if a.long:
        eligible=[(name,r) for name,r in report['aggregate'].items() if name!='baseline' and r['seeds']==len(a.seeds)
            and (a.skip_parity or required(name) in parity_ok)]
        if eligible:
            def quality_gate(r):
                return r['worst_seed_single_program_fraction']<=.25 and r['worst_seed_short_note_fraction']<=.20
            def score(item):
                name,r=item
                return (not quality_gate(r),-r['ai_fraction'],r['worst_seed_single_program_fraction'],
                        r['worst_seed_short_note_fraction'],r['p95_rtf'],r['median_rtf'])
            name,selected=min(eligible,key=score if a.v2 else lambda x:(-x[1]['ai_fraction'],x[1]['dominant_share'] if x[1]['dominant_share'] is not None else 1.,x[1]['median_rtf']))
            report['selection']=dict(config=name,diagnostic_quality_gate=quality_gate(selected),
                limitation='heuristic only; does not replace listening or interaction tests')
            trials=[(a.bpm,a.seeds[0]+1000)]
            if a.v2:trials.append((144 if a.bpm!=144 else 108,a.seeds[0]+1001))
            report['long_runs']=[]
            for bpm,seed in trials:
                label=f'long-{name}-{bpm}-{seed}' if a.v2 else 'long-'+name
                r,rc=execute(label,'benchmark_live_neural.py',base+configs[name]+['--bpm',str(bpm),'--seed',str(seed),'--windows','100','--require-target','--include-notes'])
                if r:
                    r['seed']=seed
                    summary={'config':name,'bpm':bpm,'performance_target_met':rc==0,**summarize_run(r)}
                    report['long_runs'].append(summary)
                    report['long']=summary if not a.v2 else report.get('long',summary)
                    write_midi(r,a.output/(label+'.mid'))
                save()
    print(json.dumps({**report,'runs':{k:{i:v for i,v in r.items() if i!='rtf'} for k,r in report['runs'].items()}},indent=2))

if __name__=='__main__':main()
