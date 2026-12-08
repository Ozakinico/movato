"""Offline WAV + JSON export, without webcam or sounddevice."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import wave
import numpy as np
from music import Engine, Expression
from music_audio import render_bar


def export(path,seed,bpm,bars,expression,mode="auto",rise=False):
    rate=44100
    engine=Engine(seed,mode)
    audio=np.zeros(int((bars*240/bpm+.5)*rate),dtype=np.float32)
    records=[]
    for i in range(bars):
        e=Expression(.18+.72*i/max(1,bars-1),.25+.5*i/max(1,bars-1),expression.swing) if rise else expression
        bar=engine.generate(e)
        records.append({"expression":asdict(e),"bar":asdict(bar)})
        for offset,sample in render_bar(bar,bpm,rate):
            start=round((i*240/bpm+offset)*rate)
            n=min(len(sample),len(audio)-start)
            if n>0:
                audio[start:start+n]+=sample[:n]
    peak=float(np.max(np.abs(audio)))
    if peak>.85:
        audio*=.85/peak
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),"wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate)
        f.writeframes((np.clip(audio,-1,1)*32767).astype("<i2").tobytes())
    path.with_suffix(".json").write_text(json.dumps({"seed":seed,"bpm":bpm,"tonic":engine.tonic,"mode":engine.mode,"bars":records},indent=2),encoding="utf-8")
    print(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--bpm",type=float,default=108)
    p.add_argument("--bars",type=int,default=12)
    p.add_argument("--energy",type=float,default=.42)
    p.add_argument("--register",type=float,default=.5)
    p.add_argument("--swing",type=float,default=0.)
    p.add_argument("--mode",choices=("auto","major","minor"),default="auto")
    p.add_argument("--output",default="auditions/music.wav")
    p.add_argument("--demo",action="store_true")
    a=p.parse_args()
    if not 40<=a.bpm<=220 or not 1<=a.bars<=128:
        p.error("BPM 40–220; bars 1–128")
    if a.demo:
        for name,e,rise in [("gentle",Expression(.15,.3,0),False),("energetic",Expression(.9,.7,.12),False),("rising",Expression(.4,.5,0),True)]:
            export(Path(a.output).parent/(name+".wav"),a.seed,a.bpm,a.bars,e,a.mode,rise)
    else:
        export(a.output,a.seed,a.bpm,a.bars,Expression(a.energy,a.register,a.swing),a.mode)


if __name__=="__main__":
    main()
