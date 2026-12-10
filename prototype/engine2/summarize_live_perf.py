"""Summarize actual camera/audio live session logs; never count bridges as AI."""
import argparse,json,statistics,math
from pathlib import Path

def summarize(rows):
    startup=[];phrases=[];inference=[];samples=[];last=None;pending_start=True
    for x in rows:
        if x.get('composer')=='neural-live':pending_start=True
        if 'phrase' in x:
            if pending_start:
                startup.append(x);pending_start=False
            else:phrases.append(x)
        if 'neural_inference' in x:inference.append(x['neural_inference'])
        if 'performance_sample' in x and x.get('state')=='PERFORMING':samples.append(x)
        if 'audio_flags' in x:last=x
    rtf=[x['rtf'] for x in inference if 'rtf' in x]
    count=len(phrases);ai=sum(x['phrase']=='model' for x in phrases)
    stats=dict(windows=count,ai_windows=ai,ai_fraction=ai/count if count else None,
        bridge_windows=sum(x['phrase']=='bridge' for x in phrases),
        fallback_windows=sum(x['phrase']=='fallback' for x in phrases),
        startup_sources=[x['phrase'] for x in startup],
        inference_windows=len(inference),
        median_rtf=statistics.median(rtf) if rtf else None,
        p95_rtf=sorted(rtf)[math.ceil(.95*len(rtf))-1] if rtf else None,
        deadline_misses=sum(not x.get('deadline_met',False) for x in inference),
        audio_flags=last.get('audio_flags') if last else None,
        late_events=last.get('late_events') if last else None,
        callback_peak=max((x.get('callback_peak',0.) for x in rows),default=0.),
        camera_enabled=any(x.get('camera') is not None for x in rows if 'camera' in x),
        frame_samples=len(samples),
        median_fps=statistics.median([x['performance_sample']['fps'] for x in samples if x['performance_sample']['fps'] is not None]) if any(x['performance_sample']['fps'] is not None for x in samples) else None,
        max_frame_p95_ms=max((x['performance_sample']['frame_p95_ms'] for x in samples),default=None))
    stats['target_met']=(count>=100 and ai/count>=.99 and len(rtf)>=ai and
        stats['median_rtf'] is not None and stats['median_rtf']<=.3 and
        stats['camera_enabled'] and bool(samples) and stats['audio_flags']==0 and stats['late_events']==0 and stats['callback_peak']<1.)
    return stats

def main():
    p=argparse.ArgumentParser()
    p.add_argument('log',type=Path)
    p.add_argument('--require-target',action='store_true')
    p.add_argument('--output',type=Path)
    a=p.parse_args();result=summarize(json.loads(a.log.read_text()))
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if a.require_target and not result['target_met']:raise SystemExit(1)

if __name__=='__main__':main()
