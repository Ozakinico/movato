"""Native synth smoke for CI and local SoundFont verification."""
import argparse,json
from pathlib import Path
from score_mix import read_wav
from export_take import audio_metrics
def verify(base):
    base=Path(base)
    j=json.loads(base.with_name(base.name+'-hybrid.json').read_text())
    balance=j['stem_balance']
    audio={}
    for suffix in ('raw','hybrid-unmixed','hybrid','hybrid-balanced','baseline'):
        p=base.with_name(base.name+'-'+suffix+'.wav')
        x,rate=read_wav(p)
        if not len(x) or rate!=44100:raise AssertionError('invalid audio')
        m=audio_metrics(p);audio[suffix]=m
        if m['rms']<=.00001:raise AssertionError('unexpected silence '+suffix)
    if audio['hybrid-balanced']['peak']>.891:raise AssertionError('balanced output clipped')
    if not balance['stems']:raise AssertionError('no stems')
    for name,stem in balance['stems'].items():
        path=base.with_name(base.name+'-hybrid-stems')/stem['file']
        if not path.is_file():raise AssertionError('missing stem '+name)
    print(json.dumps(dict(audio=audio,stem_count=len(balance['stems']),sample_peak=balance['sample_peak'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);a=p.parse_args();verify(a.base)
