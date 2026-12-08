"""Same symbolic take, same native bank/scheduler as live. No model, camera or soundcard.
Render serially to avoid holding multiple sample libraries in RAM.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import time
import wave
import numpy as np
from audio_bank import Bank,read_bank
from live_audio import Scheduler
from live_controls import Intent
from midi_io import read_midi
from playing import plan_playing,expression_values
from export_take import audio_metrics


def render(notes,intent,path,soundfont,patches,quality,sfizz_lib=None,max_sfz=3,exact=True,rate=48000,block=256):
    notes=tuple(notes)
    if not notes:
        raise ValueError("empty take")
    programs=sorted({n.program for n in notes if n.program!=128})
    scheduler=Scheduler(rate,programs)
    # Offline: do not require an unused drum patch or SF2 drum preset.
    if not any(n.program==128 for n in notes):
        scheduler.channels.pop(128,None)
    played=plan_playing(notes,intent,patches,approximate=not exact,fit=not exact)
    if exact and [x.note for x in played]!=sorted(notes,key=lambda n:(n.start,n.program,n.pitch)):
        raise ValueError("exact comparison would change the notes; choose a playable non-overlapping take")
    started=time.perf_counter()
    bank=Bank(soundfont,scheduler.channels,rate,block,quality,patches,sfizz_lib,max_sfz)
    loaded=time.perf_counter()
    frames=round((max(x.note.end for x in played)+1.5)*rate)
    out=np.empty((block,2),dtype=np.float32)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    try:
        for p in programs:
            for cc,val in zip((1,11),expression_values(intent)):
                scheduler.expression(p,cc,val)
        for item in played:
            n=item.note
            scheduler.note(n.start,n.duration,n.pitch,n.program,n.velocity,item.style)
        with wave.open(str(path),"wb") as wav:
            wav.setnchannels(2);wav.setsampwidth(2);wav.setframerate(rate)
            for index in range(0,frames,block):
                count=min(block,frames-index)
                def write(a,b,samples):
                    out[a:b]=samples
                scheduler.block(index/rate,count,bank,write)
                wav.writeframes((np.clip(out[:count],-1,1)*32767).astype("<i2").tobytes())
        elapsed=time.perf_counter()-loaded
        return {"quality":quality,"exact":exact,"input_notes":len(notes),"rendered_notes":len(played),
                "load_seconds":loaded-started,"render_seconds":elapsed,"realtime_factor":elapsed/(frames/rate),
                "peak_before_clip":bank.peak,"clipped_slices":bank.clipped_blocks,"late_events":scheduler.late,
                "keyswitches":bank.switches,"deferred_switches":bank.deferred_switches,
                "audio":audio_metrics(path),"playing":[{"note":asdict(x.note),"style":x.style} for x in played]}
    finally:
        bank.delete()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("midi",type=Path)
    p.add_argument("--soundfont",type=Path)
    p.add_argument("--bank",type=Path)
    p.add_argument("--sfizz-lib",type=Path)
    p.add_argument("--max-sfz",type=int,choices=range(1,9),default=3)
    p.add_argument("--quality",choices=("light","balanced","cinematic"),default="light")
    p.add_argument("--compare",action="store_true",help="render SF2 then hybrid with identical notes and quality")
    p.add_argument("--adapt",action="store_true",help="allow generated notes to be octave fitted/shortened instead of exact A/B")
    p.add_argument("--bpm",type=float,default=108.)
    p.add_argument("--energy",type=float,default=.45)
    p.add_argument("--articulation",type=float,default=.5)
    p.add_argument("--tension",type=float,default=.5)
    p.add_argument("--output",type=Path,default=Path("auditions/bank"))
    a=p.parse_args()
    if not 43<=a.bpm<=210 or any(not 0<=v<=1 for v in (a.energy,a.articulation,a.tension)):
        p.error("invalid intent")
    if a.compare and (not a.soundfont or not a.bank or a.adapt):
        p.error("exact A/B requires --soundfont and --bank, without --adapt")
    if not a.soundfont and not a.bank:
        p.error("choose at least one sound bank")
    notes=read_midi(a.midi)
    intent=Intent(a.bpm,a.energy,articulation=a.articulation,tension=a.tension)
    patches=read_bank(a.bank) if a.bank else {}
    jobs=[("sf2",{}) ,("hybrid",patches)] if a.compare else [("render",patches)]
    for label,ps in jobs:
        target=a.output.parent/(a.output.name+"."+label+".wav")
        result=render(notes,intent,target,a.soundfont,ps,a.quality,a.sfizz_lib,a.max_sfz,not a.adapt)
        target.with_suffix(".json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(target,json.dumps({k:v for k,v in result.items() if k!="playing"}))

if __name__=="__main__":
    main()
