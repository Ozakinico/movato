"""Compare profiles with one local model load. Two modes distinguish generation and arrangement."""
import argparse
import json
from pathlib import Path
import shutil
import time
from export_take import save_take
from midi_io import read_midi


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seconds",type=float,default=8.)
    p.add_argument("--bpm",type=float,default=108.)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--profiles",nargs="+",choices=("calm","balanced","drive","raw"),default=["calm","balanced","drive"])
    p.add_argument("--same-source",action="store_true",help="reuse identical unguided notes to isolate arrangement/performance")
    p.add_argument("--offline",action="store_true")
    p.add_argument("--device",choices=("cpu","mps"),default="cpu")
    p.add_argument("--soundfont",type=Path)
    p.add_argument("--locked-midi",type=Path)
    p.add_argument("--max-events",type=int,default=384)
    p.add_argument("--output",type=Path,default=Path("auditions/compare"))
    a=p.parse_args()
    if not 0<a.seconds<=30 or not 40<=a.bpm<=220 or not 0<=a.seed<2**32 or not 1<=a.max_events<=1024:
        p.error("check seconds 0–30, BPM 40–220, seed, event budget")
    if a.soundfont and (not a.soundfont.is_file() or not shutil.which("fluidsynth")):
        p.error("provide an existing SoundFont and install fluidsynth")
    from models import Anticipatory,MODEL
    locked=read_midi(a.locked_midi,True) if a.locked_midi else []
    a.output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    model=Anticipatory(a.device,offline=a.offline)
    load_seconds=time.monotonic()-start
    base=None
    base_time=0.
    if a.same_source:
        start=time.monotonic()
        base=model.generate(a.seconds,a.seed,locked,max_events=a.max_events,profile="raw",bpm=a.bpm)
        base_time=time.monotonic()-start
    records=[]
    for profile in dict.fromkeys(a.profiles):
        start=time.monotonic()
        raw=base if base is not None else model.generate(a.seconds,a.seed,locked,max_events=a.max_events,profile=profile,bpm=a.bpm)
        generation_seconds=base_time if base is not None else time.monotonic()-start
        meta={"backend":"anticipation","model":MODEL,"revision":model.revision,"seed":a.seed,"same_source":a.same_source,"load_seconds":load_seconds,"generation_seconds":generation_seconds}
        log=save_take(a.output/profile,raw,locked,a.bpm,profile,0.,meta,a.soundfont)
        records.append({k:v for k,v in log.items() if k!="notes"})
        (a.output/"summary.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
        print(profile,log["metrics"]["arranged"])
    print("Auditions:",a.output)


if __name__=="__main__":
    main()
