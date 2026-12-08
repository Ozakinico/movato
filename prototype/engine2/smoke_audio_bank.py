"""Native sfizz smoke using a generated original WAV; no commercial sound assets.
Run manually with --sfizz-lib pointing to 1.2.3 shared library.
"""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import wave
import array
from audio_bank import Bank,Patch

p=argparse.ArgumentParser()
p.add_argument("--sfizz-lib",required=True)
a=p.parse_args()
with TemporaryDirectory() as d:
    root=Path(d)
    with wave.open(str(root/"tone.wav"),"wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
        w.writeframes(array.array("h",(int(8000*math.sin(2*math.pi*440*i/48000)) for i in range(24000))).tobytes())
    sfz=root/"test.sfz"
    sfz.write_text("<region> sample=tone.wav key=69 ampeg_attack=0.005 ampeg_release=0.05")
    bank=Bank(None,{0:0},48000,256,patches={0:Patch(sfz)},sfizz_lib=a.sfizz_lib,max_sfz=1)
    try:
        bank.noteon(0,69,100)
        for _ in range(12):
            bank.get_samples(256)
        assert bank.peak>0.001,"native renderer produced no sound"
        bank.noteoff(0,69)
        bank.all_sounds_off(0)
        print("Native sfizz smoke OK; peak",bank.peak)
    finally:
        bank.delete()
