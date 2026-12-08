"""Shared offline audition/export pipeline. No camera, no network, no model dependency."""
from dataclasses import asdict
from pathlib import Path
import array
import json
import math
import shutil
import subprocess
import sys
import wave
from arrangement import arrange
from metrics import summarize
from midi_io import write_midi
from performance import shape_performance


def audio_metrics(path):
    with wave.open(str(path),"rb") as f:
        if f.getsampwidth()!=2:
            return {"format":"non-PCM16"}
        samples=array.array("h",f.readframes(f.getnframes()))
        channels=f.getnchannels()
        rate=f.getframerate()
    if sys.byteorder=="big":
        samples.byteswap()
    peak=max((abs(x) for x in samples),default=0)/32768
    rms=math.sqrt(sum((x/32768)**2 for x in samples)/max(1,len(samples)))
    return {"peak":round(peak,5),"rms":round(rms,5),"clipped_fraction":sum(abs(x)>=32767 for x in samples)/max(1,len(samples)),"seconds":len(samples)/max(1,channels*rate)}


def render(mid,wav,soundfont,gain=.32):
    if not Path(soundfont).is_file() or not shutil.which("fluidsynth"):
        raise ValueError("provide an existing licensed SoundFont and install fluidsynth")
    subprocess.run(["fluidsynth","-ni","-g",str(gain),"-F",str(wav),"-r","44100","-O","s16","-T","wav",str(soundfont),str(mid)],check=True,timeout=180)
    return audio_metrics(wav)


def save_take(base,raw,locked,bpm,profile,swing,metadata,soundfont=None):
    base=Path(base)
    base.parent.mkdir(parents=True,exist_ok=True)
    raw,locked=tuple(raw),tuple(locked)
    if not raw:
        raise RuntimeError("model returned no valid generated notes")
    cleaned=arrange(raw,locked,"raw",15)
    notes=shape_performance(arrange(raw,locked,profile),bpm,profile,swing)
    if not notes:
        raise RuntimeError("arrangement returned no notes")
    mid=base.with_suffix(".mid")
    raw_mid=base.with_suffix(".raw.mid")
    write_midi(raw_mid,cleaned,bpm)
    write_midi(mid,notes,bpm)
    log=dict(metadata)
    log.update({"profile":profile,"swing":swing,"bpm_metadata":bpm,"raw_notes":len(raw),"output_notes":len(notes),"metrics":{"raw":summarize(cleaned),"arranged":summarize(notes)},"notes":[asdict(n) for n in notes]})
    path=base.with_suffix(".json")
    # Save the symbolic output even if optional audio rendering subsequently fails.
    path.write_text(json.dumps(log,indent=2),encoding="utf-8")
    if soundfont:
        log["soundfont"]=Path(soundfont).name
        log["audio"]={
            "raw":render(raw_mid,base.with_suffix(".raw.wav"),soundfont),
            "arranged":render(mid,base.with_suffix(".wav"),soundfont),
        }
        path.write_text(json.dumps(log,indent=2),encoding="utf-8")
    return log
