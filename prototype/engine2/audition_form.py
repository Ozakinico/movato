"""Deterministic symbolic integration audition; fallback only, no camera/model.
Produces MIDI + JSON, optional WAV via installed FluidSynth. Not a quality verdict."""
import argparse,json
from pathlib import Path
from dataclasses import asdict
from composition import Director,weave_theme
from live import Fallback
from live_controls import Intent
from orchestration import orchestrate
from playing import plan_playing
from midi_io import write_midi
from export_take import render
from ensembles import select_programs
from dataclasses import replace

def audition(bars,seed,ensemble):
    programs=select_programs(ensemble)
    d=Director(programs);fallback=Fallback(seed,programs)
    result=[];trace=[];clock=0.
    for i in range(bars):
        # Deliberate changing input trajectory for repeatable evaluation, not an automatic song plan.
        e=(.22,.55,.87,.48)[(i//4)%4]
        v=Intent(108.,e,.5,0.,.4,.6)
        fallback.align(d)
        theme=d.recall(v,240/v.bpm)
        raw=fallback(v,1)
        notes=orchestrate(weave_theme(raw,theme,v.profile,len(programs)),programs,v,theme=theme,context=d.last,seconds=240/v.bpm)
        played=[x.note for x in plan_playing(notes,v)]
        if theme: d.returned()
        d.observe(played,v)
        result.extend(replace(n,start=n.start+clock) for n in played)
        trace.append({"bar":i+1,"state":d.state,"key":d.tonal(),"theme":bool(theme),"energy":e,"notes":len(played)})
        clock+=240/v.bpm
    # Simulated user requests ending at chosen point; the engine itself imposes no duration.
    for n in d.close_notes(v,duration=.9):
        result.append(replace(n,start=n.start+clock))
    return result,trace

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bars",type=int,default=16)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--ensemble",default="compact")
    p.add_argument("--soundfont",type=Path)
    p.add_argument("--output",type=Path,default=Path("auditions/form"))
    a=p.parse_args()
    if not 1<=a.bars<=512: p.error("audition length must be 1–512 bars")
    notes,trace=audition(a.bars,a.seed,a.ensemble)
    write_midi(a.output.with_suffix(".mid"),notes,108.)
    meta={"source":"fallback only","seed":a.seed,"ensemble":a.ensemble,"bars":trace,"notes":[asdict(n) for n in notes]}
    if a.soundfont: meta["audio"]=render(a.output.with_suffix(".mid"),a.output.with_suffix(".wav"),a.soundfont)
    a.output.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(f"{len(notes)} notes; {sum(x['theme'] for x in trace)} recalled motifs; {a.bars} bars")
if __name__=="__main__": main()
