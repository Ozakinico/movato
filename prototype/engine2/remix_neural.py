"""Reopen an exported Score and edit instrument faders without loading any AI."""
import argparse,json
from dataclasses import replace
from pathlib import Path
from score_export import score_from_json,save_score
from score_mix import ChannelMix,plan_mix
from score_groove import Groove

def parse_assignment(s):
    try:
        a,b=s.split('=',1);p,v=int(a),int(b)
        if not 0<=p<=127 or not 0<=v<=127:raise ValueError()
        return p,v
    except ValueError:raise argparse.ArgumentTypeError('use GM program=value, both 0–127')

def edit_mix(score,mix,*,volume=(),pan=(),reverb=()):
    overrides={}
    active={v.program for v in score.voices}
    for field,items in (('volume',volume),('pan',pan),('reverb',reverb)):
        for p,val in items:
            if p not in active:raise ValueError(f'program {p} not present')
            if not 0<=val<=127:raise ValueError('MIDI value 0–127')
            overrides.setdefault(p,{})[field]=val
    return {v.name:replace(mix[v.name],**overrides.get(v.program,{})) for v in score.voices}

def reopen(path):
    data=json.loads(Path(path).read_text(encoding='utf8'))
    score=score_from_json(data)
    mix={k:ChannelMix(**{**v,'expression':tuple(v.get('expression',()))}) for k,v in data.get('mix',{}).items()}
    if not mix:mix=plan_mix(score)
    if set(mix)!={v.name for v in score.voices}:raise ValueError('mix/voice mismatch')
    groove=None
    if 'performance' in data and 'groove' in data['performance']:
        g=data['performance']['groove']
        groove=Groove(**{**g,'levels':tuple(g.get('levels',()))})
    return score,mix,groove,data

def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path,help='score JSON, e.g. directed-hybrid.json')
    p.add_argument('--volume',type=parse_assignment,action='append',default=[])
    p.add_argument('--pan',type=parse_assignment,action='append',default=[])
    p.add_argument('--reverb',type=parse_assignment,action='append',default=[])
    p.add_argument('--soundfont',type=Path)
    p.add_argument('--stems',action='store_true')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.stems and not a.soundfont:p.error('--stems needs --soundfont')
    score,mix,groove,data=reopen(a.source)
    mix=edit_mix(score,mix,volume=a.volume,pan=a.pan,reverb=a.reverb)
    out=a.output or a.source.with_name(a.source.stem+'-remix')
    if out.with_suffix('.json').resolve()==a.source.resolve():p.error('use a different output to keep the original')
    save_score(out,score,a.soundfont,analysis=data.get('analysis'),groove=groove,mix=mix,stems=a.stems,
        expressive=data.get('expressive_gate',True))
    print('Remixed without model inference:',out)
if __name__=='__main__':main()
