"""Generate MIDI and optionally render with a locally installed GM SoundFont."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import shutil
import subprocess
import time
from arrangement import arrange
from midi_io import read_midi,write_midi
from metrics import summarize
from performance import shape_performance


def main():
    p=argparse.ArgumentParser(description="movato experimental embedded music engine")
    p.add_argument("--backend",choices=("anticipation","midigpt","hybrid"),default="anticipation")
    p.add_argument("--seconds",type=float,default=8)
    p.add_argument("--bars",type=int,default=4)
    p.add_argument("--bpm",type=float,default=108)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",choices=("cpu","mps"),default="cpu")
    p.add_argument("--revision",help="optional full official Stanford model revision SHA")
    p.add_argument("--max-events",type=int,default=384)
    p.add_argument("--programs",type=int,nargs="+",help="optional GM program allow-list (128=drums), Anticipatory only")
    p.add_argument("--scale",help="optional MIDI-GPT scale preset, Anticipatory only")
    p.add_argument("--root",type=int,default=0,help="scale root pitch class")
    p.add_argument("--offline",action="store_true")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--tracks",type=int,nargs="+",default=[0,32,48],help="1–4 generated MIDI-GPT GM programs")
    p.add_argument("--locked-midi",type=Path)
    p.add_argument("--profile",choices=("calm","balanced","drive","raw"),default="balanced")
    p.add_argument("--swing",type=float,default=0.,help="explicit offbeat delay, fraction of a beat (0–0.25)")
    p.add_argument("--soundfont",type=Path)
    p.add_argument("--output",type=Path,default=Path("auditions/embedded"))
    a=p.parse_args()
    if not 0<=a.swing<=.25:
        p.error("swing must be 0–0.25")
    if not 40<=a.bpm<=220 or not 0<a.seconds<=30:
        p.error("BPM 40–220 and seconds 0–30")
    if a.backend in ("midigpt","hybrid") and a.offline and not a.checkpoint:
        p.error("offline MIDI-GPT requires a local checkpoint")
    if a.backend=="midigpt" and (a.programs or a.scale):
        p.error("use --tracks for MIDI-GPT; --programs/--scale are Anticipatory sampling controls")
    if a.backend in ("midigpt","hybrid") and a.bars not in (4,8):
        p.error("MIDI-GPT supports 4 or 8 bars in this probe")
    if a.soundfont and (not a.soundfont.is_file() or not shutil.which("fluidsynth")):
        p.error("provide an existing licensed SoundFont and install fluidsynth")
    if not 0<=a.seed<2**32:
        p.error("seed must be 0–4294967295")
    if not 1<=a.max_events<=1024 or not 0<=a.root<=11:
        p.error("max events 1–1024 and root 0–11")
    if a.programs and any(not 0<=x<=128 for x in a.programs):
        p.error("programs must be 0–128")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    from models import Anticipatory,MidiGPT,MODEL
    locked=read_midi(a.locked_midi,True) if a.locked_midi else []
    start=time.monotonic()
    if a.backend in ("anticipation","hybrid"):
        model=Anticipatory(a.device,a.revision,a.offline)
        loaded=time.monotonic()
        mask={"scale":a.scale,"root":a.root} if a.scale else None
        raw=model.generate(a.seconds,a.seed,locked,max_events=a.max_events,profile=a.profile,bpm=a.bpm,programs=a.programs,pitch_mask=mask)
        identity=MODEL
        if a.backend=="hybrid":
            # Use an actual model-generated pitched voice as the fixed score context.
            # Explicit user events retain priority and are never replaced.
            model_notes=[n for n in raw if n.program!=128]
            if not model_notes:
                raise RuntimeError("Anticipatory generated no pitched context")
            by_program={}
            for n in model_notes:
                by_program.setdefault(n.program,[]).append(n)
            lead=max(by_program,key=lambda k:(len(by_program[k]),-k))
            context=arrange(by_program[lead],locked,"raw",15)
            midigpt=MidiGPT(a.checkpoint,a.device)
            raw_path=a.output.with_suffix(".model.mid")
            generated=midigpt.generate_file(raw_path,a.bars,a.bpm,a.seed,a.profile,a.tracks,context=context)
            accompaniment=[n for n in read_midi(raw_path) if n.program in generated]
            # Keep the first model's lead, not its entire unrelated arrangement.
            raw=[n for n in context if not n.locked]+accompaniment
            identity=MODEL+" + "+str(a.checkpoint or "expressive_medium")
    else:
        model=MidiGPT(a.checkpoint,a.device)
        loaded=time.monotonic()
        raw_path=a.output.with_suffix(".model.mid")
        generated=model.generate_file(raw_path,a.bars,a.bpm,a.seed,a.profile,a.tracks,context=locked)
        raw=[n for n in read_midi(raw_path) if n.program in generated]
        identity=str(a.checkpoint or "expressive_medium")
    elapsed=time.monotonic()-loaded
    if not raw:
        raise RuntimeError("model returned no valid notes")
    notes=shape_performance(arrange(raw,locked,a.profile),a.bpm,a.profile,a.swing)
    if not notes:
        raise RuntimeError("arrangement returned no notes")
    raw_notes=arrange(raw,locked,"raw",15)
    write_midi(a.output.with_suffix(".raw.mid"),raw_notes,a.bpm)
    write_midi(a.output.with_suffix(".mid"),notes,a.bpm)
    revision=getattr(model,"revision",None) if a.backend in ("anticipation","hybrid") else None
    log={"backend":a.backend,"model":identity,"revision":revision,"seed":a.seed,"bpm_metadata":a.bpm,"profile":a.profile,"swing":a.swing,"max_events":a.max_events,"programs":a.programs,"tracks":a.tracks,"scale":a.scale,"root":a.root,"load_seconds":loaded-start,"generation_seconds":elapsed,"raw_notes":len(raw),"output_notes":len(notes),"metrics":{"raw":summarize(raw_notes),"arranged":summarize(notes)},"notes":[asdict(n) for n in notes]}
    a.output.with_suffix(".json").write_text(json.dumps(log,indent=2),encoding="utf-8")
    if a.soundfont:
        for suffix in (".raw","."):
            src=a.output.with_suffix(".raw.mid" if suffix==".raw" else ".mid")
            wav=a.output.with_suffix(".raw.wav" if suffix==".raw" else ".wav")
            subprocess.run(["fluidsynth","-ni","-g","0.5","-F",str(wav),"-r","44100",str(a.soundfont),str(src)],check=True)
    print(json.dumps({k:v for k,v in log.items() if k!="notes"},indent=2))
    print("MIDI and JSON:",a.output)


if __name__=="__main__":
    main()
