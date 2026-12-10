"""Local paired study planning and descriptive evaluation. No network or identifiers
beyond a researcher-assigned participant code. Not a validated psychometric scale.
"""
import argparse,json,re,statistics,shlex
from pathlib import Path

CONDITIONS={'A':'adaptive-shape-m2','B':'expressive-m2'}
QUESTIONS={
    'agency':'I felt that my movement shaped the music.',
    'response':'The music responded when I expected it to.',
    'predictability':'I could predict how my movements would change the music.',
    'musicality':'The generated music was musically satisfying.',
    'continuity':'The music felt continuous and coherent.',
    'enjoyment':'I enjoyed performing with the system.',
    'ease':'I found the performance easy to control.',
}
METRICS=('ai_fraction','median_rtf','worker_median_rtf','callback_peak','tracking_fraction',
         'strict_tracking_fraction','usable_expression_fraction','request_to_phrase_median_seconds')
def plan(participant,windows=24,seed=1042,bpm=108):
    if not re.fullmatch(r'P[0-9]{2,6}',participant):raise ValueError('use a pseudonym such as P01')
    if windows<8 or not 43<=bpm<=210 or not 0<=seed<2**32:raise ValueError('invalid trial settings')
    order=['A','B'] if int(participant[1:])%2 else ['B','A']
    return dict(schema=1,participant=participant,order=order,windows=windows,bpm=bpm,seed=seed,
        questions=QUESTIONS,scale={'1':'strongly disagree','7':'strongly agree'},
        sessions=[dict(condition=k,preset=CONDITIONS[k],ratings={q:None for q in QUESTIONS},
            comment='',completed=False) for k in order])

def write_new(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,ensure_ascii=False)

def collect(root,participant):
    path=root/participant/'ratings.json'
    d=json.loads(path.read_text())
    expected=plan(participant,d['windows'],d['seed'],d['bpm'])
    if d['participant']!=participant or d['order']!=expected['order']:raise ValueError('participant/order mismatch')
    if [x['condition'] for x in d['sessions']]!=expected['order']:raise ValueError('session order mismatch')
    ratings={};metrics={};problems=[]
    for s in d['sessions']:
        k=s['condition']
        if s['preset']!=CONDITIONS[k]:raise ValueError('preset mismatch')
        if not s.get('completed'):problems.append(k+': incomplete participant rating')
        if set(s['ratings'])!=set(QUESTIONS) or any(type(v) is not int or not 1<=v<=7 for v in s['ratings'].values()):
            problems.append(k+': missing/invalid 1–7 ratings')
        ratings[k]=s['ratings']
        p=root/participant/(k+'-summary.json')
        if not p.is_file():
            problems.append(k+': missing summary');continue
        m=json.loads(p.read_text())
        cfg=m.get('configuration',{})
        if (m.get('preset')!=CONDITIONS[k] or m.get('windows')!=d['windows'] or not m.get('trial_finished')
            or m.get('sessions')!=1 or m.get('interruptions')!=0 or m.get('errors')
            or cfg.get('bpm')!=d['bpm'] or cfg.get('guided_trial') is not True or cfg.get('performance_ui') is not True
            or m.get('performance_seed')!=d['seed']):
            problems.append(k+': trial configuration/completion mismatch')
        metrics[k]={x:m.get(x) for x in METRICS}
    return dict(participant=participant,order=''.join(d['order']),ratings=ratings,metrics=metrics,problems=problems)

def aggregate(records):
    complete=[r for r in records if not r['problems']]
    def paired(field,keys):
        result={}
        for k in keys:
            vals=[r[field]['B'][k]-r[field]['A'][k] for r in complete
                  if r[field]['A'].get(k) is not None and r[field]['B'].get(k) is not None]
            result[k]=dict(n=len(vals),median_B_minus_A=statistics.median(vals) if vals else None,
                B_higher=sum(v>0 for v in vals),A_higher=sum(v<0 for v in vals),ties=sum(v==0 for v in vals))
        return result
    return dict(participants=len(records),complete_pairs=len(complete),
        order_counts={o:sum(r['order']==o for r in complete) for o in ('AB','BA')},
        ratings=paired('ratings',QUESTIONS),metrics=paired('metrics',METRICS),
        incomplete=[{'participant':r['participant'],'problems':r['problems']} for r in records if r['problems']],
        limitation='Descriptive paired comparison; bundled conditions, no blinding, no causal or statistical significance claim.')

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    init=sub.add_parser('init')
    init.add_argument('participant');init.add_argument('--root',type=Path,default=Path('auditions/study'))
    init.add_argument('--windows',type=int,default=24);init.add_argument('--seed',type=int,default=1042)
    init.add_argument('--bpm',type=int,default=108);init.add_argument('--soundfont',type=Path,required=True)
    analyse=sub.add_parser('analyze');analyse.add_argument('--root',type=Path,default=Path('auditions/study'))
    analyse.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:
        if a.command=='init':
            d=plan(a.participant,a.windows,a.seed,a.bpm)
            base=a.root/a.participant
            if not a.soundfont.is_file():raise ValueError('SoundFont does not exist')
            write_new(base/'ratings.json',d)
            for k in d['order']:
                args=['python','live.py','--preset',CONDITIONS[k],'--performance-ui','--guided-trial','--protect-output',
                      '--bpm',str(a.bpm),'--seed',str(a.seed),'--trial-windows',str(a.windows),
                      '--soundfont',str(a.soundfont),'--log',str(base/(k+'-perf.json')),'--record',str(base/k)]
                print(shlex.join(args))
                print(shlex.join(['python','summarize_live_perf.py',str(base/(k+'-perf.json')),
                                   '--output',str(base/(k+'-summary.json'))]))
            print('Record ratings immediately after each condition in',base/'ratings.json')
        else:
            paths=sorted(a.root.glob('P*/ratings.json'))
            records=[]
            for path in paths:
                try:records.append(collect(a.root,path.parent.name))
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    records.append(dict(participant=path.parent.name,problems=[str(exc)]))
            result=aggregate(records)
            write_new(a.output,result)
            print(json.dumps(result,indent=2,ensure_ascii=False))
    except (ValueError,OSError) as exc:p.error(str(exc))
if __name__=='__main__':main()
