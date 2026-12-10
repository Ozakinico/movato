"""Optional native SFZ instruments, lightweight GM fallback, shared float mix.
No native library is loaded until a bank using it is opened. No sample assets bundled.
"""
from dataclasses import dataclass,field
from pathlib import Path
import ctypes as C
from ctypes.util import find_library
import json
import math


@dataclass(frozen=True)
class Quality:
    voices: int
    sfz_voices: int
    preload: int
    gain: float
    reverb: float
    chorus: int


QUALITY={
    "light":Quality(48,16,4096,.22,.12,0),
    "balanced":Quality(80,24,8192,.22,.22,0),
    "cinematic":Quality(112,32,16384,.20,.32,0),
}


@dataclass(frozen=True)
class Patch:
    path: Path
    gain: float=.6
    pan: float=0.
    keyswitches: dict=field(default_factory=dict)
    default_style: str="normal"
    playable: tuple=(0,127)
    expression_cc: tuple=()


def read_bank(path):
    """Explicit opt-in external assets. Relative paths resolve against manifest."""
    path=Path(path).resolve()
    data=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data,dict) or set(data)!={"sfz"} or not isinstance(data["sfz"],dict):
        raise ValueError("bank must contain an sfz object keyed by GM program")
    patches={}
    for key,value in data["sfz"].items():
        program=int(key)
        if not 0<=program<=128 or str(program)!=key or program in patches:
            raise ValueError("invalid or duplicate GM program")
        if not isinstance(value,dict) or not set(value)<= {"path","gain","pan","keyswitches","default_style","playable","expression_cc"} or "path" not in value:
            raise ValueError("patch requires path, optional gain/pan")
        p=(path.parent/value["path"]).resolve()
        gain=float(value.get("gain",.6))
        pan=float(value.get("pan",0.))
        if p.suffix.lower()!=".sfz" or not p.is_file() or not 0<gain<=1 or not -1<=pan<=1:
            raise ValueError(f"invalid SFZ patch {key}: {p}")
        from playing import STYLES
        switches=value.get("keyswitches",{})
        playable=tuple(value.get("playable",[0,127]))
        default=value.get("default_style","normal")
        cc=tuple(value.get("expression_cc",[]))
        if (len(playable)!=2 or any(type(x) is not int for x in playable)
            or not 0<=playable[0]<=playable[1]<=127):
            raise ValueError("invalid playable range")
        if (not isinstance(switches,dict) or any(k not in STYLES or type(v) is not int or not 0<=v<=127
            or playable[0]<=v<=playable[1] for k,v in switches.items())
            or len(set(switches.values()))!=len(switches)
            or (switches and default not in switches) or default not in STYLES
            or any(type(n) is not int or n not in (1,11) for n in cc)
            or len(set(cc))!=len(cc)
            or (program==128 and (switches or cc))):
            raise ValueError("invalid latching keyswitch/default/expression mapping")
        patches[program]=Patch(p,gain,pan,switches,default,playable,cc)
    return patches


def active_patches(patches,programs,limit):
    selected={p:patches[p] for p in programs if p in patches}
    if len(selected)>limit:
        raise ValueError(f"{len(selected)} active SFZ patches exceeds budget {limit}")
    return selected


def pan_gains(pan):
    # Balance existing stereo image; centre leaves both channels intact.
    return math.sqrt(1-max(0.,pan)),math.sqrt(1+min(0.,pan))


def sfizz_library(explicit=None):
    path=str(explicit) if explicit else find_library("sfizz")
    if not path:
        raise RuntimeError("sfizz native shared library not found; pass --sfizz-lib /path/to/libsfizz.dylib")
    lib=C.CDLL(path)
    p,i,f=C.c_void_p,C.c_int,C.c_float
    ptr=C.POINTER(f)
    signatures={
        "create_synth":([],p),"free":([p],None),
        "load_file":([p,C.c_char_p],C.c_bool),
        "set_sample_rate":([p,f],None),"set_samples_per_block":([p,i],None),
        "set_preload_size":([p,C.c_uint],None),"set_num_voices":([p,i],None),
        "send_note_on":([p,i,i,i],None),"send_note_off":([p,i,i,i],None),
        "send_cc":([p,i,i,i],None),"all_sound_off":([p],None),
        "render_block":([p,C.POINTER(ptr),i,i],None),
    }
    for name,(args,result) in signatures.items():
        fn=getattr(lib,"sfizz_"+name)
        fn.argtypes=args
        fn.restype=result
    return lib


class SfizzVoice:
    """One native instrument; bounded scratch buffers allocated before playback."""
    def __init__(self,lib,patch,rate,block,quality):
        import os
        import numpy as np
        self.lib=lib
        self.patch=patch
        self.style=None
        self.handle=lib.sfizz_create_synth()
        if not self.handle:
            raise RuntimeError("sfizz_create_synth failed")
        try:
            lib.sfizz_set_sample_rate(self.handle,float(rate))
            lib.sfizz_set_samples_per_block(self.handle,block)
            lib.sfizz_set_preload_size(self.handle,quality.preload)
            lib.sfizz_set_num_voices(self.handle,quality.sfz_voices)
            if not lib.sfizz_load_file(self.handle,os.fsencode(patch.path)):
                raise RuntimeError(f"sfizz could not load {patch.path}")
            self.buffer=np.zeros((2,block),dtype=np.float32)
            ptr=C.POINTER(C.c_float)
            self.pointers=(ptr*2)(*(row.ctypes.data_as(ptr) for row in self.buffer))
            self.left,self.right=(g*patch.gain for g in pan_gains(patch.pan))
        except BaseException:
            self.close()
            raise

    def articulate(self,style):
        if not self.patch.keyswitches:
            return False
        style=style if style in self.patch.keyswitches else self.patch.default_style
        if style==self.style:
            return False
        key=self.patch.keyswitches[style]
        # Explicitly latching sw_last patch; never guess a momentary keyswitch.
        self.lib.sfizz_send_note_on(self.handle,0,key,64)
        self.lib.sfizz_send_note_off(self.handle,0,key,0)
        self.style=style
        return True

    def noteon(self,pitch,velocity):
        if self.style is None:
            self.articulate(self.patch.default_style)
        self.lib.sfizz_send_note_on(self.handle,0,pitch,velocity)

    def noteoff(self,pitch):
        self.lib.sfizz_send_note_off(self.handle,0,pitch,0)

    def cc(self,number,value):
        self.lib.sfizz_send_cc(self.handle,0,number,value)

    def reset(self):
        self.lib.sfizz_all_sound_off(self.handle)
        self.style=None

    def mix(self,out,frames):
        self.lib.sfizz_render_block(self.handle,self.pointers,2,frames)
        out[:frames,0]+=self.buffer[0,:frames]*self.left
        out[:frames,1]+=self.buffer[1,:frames]*self.right

    def close(self):
        if self.handle:
            self.lib.sfizz_free(self.handle)
            self.handle=None


class Bank:
    """Routing by channel. All loading and construction occur off the audio callback."""
    def __init__(self,soundfont,channels,rate,block,quality="light",patches=None,sfizz_lib=None,max_sfz=3,*,preload_sf2=False,role_seating=False):
        import numpy as np
        self.np=np
        self.fluid=None
        self.sfz={}
        self.block=block
        self.buffer=np.empty((block,2),dtype=np.float32)
        q=QUALITY[quality]
        patches=active_patches(patches or {},channels,max_sfz)
        self.mode=quality
        self.peak=0.
        self.clipped_blocks=0
        self.switches=0
        self.deferred_switches=0
        from room import Room
        self.room=Room(rate,block,{"light":0.,"balanced":.10,"cinematic":.18}[quality])
        try:
            sf2_channels={p:c for p,c in channels.items() if p not in patches}
            if sf2_channels:
                import fluidsynth
                if soundfont is None or not Path(soundfont).is_file():
                    raise ValueError("a GM SoundFont is required for programs without an SFZ patch")
                opts={"synth.polyphony":q.voices,"synth.cpu-cores":1,
                      "synth.chorus.active":q.chorus,"synth.reverb.active":int(quality=="light"),
                      "synth.reverb.level":q.reverb,"synth.reverb.room-size":.45,
                      "synth.reverb.damp":.5,"synth.dynamic-sample-loading":int(not preload_sf2)}
                self.fluid=fluidsynth.Synth(gain=q.gain,samplerate=float(rate),channels=16,**opts)
                sfid=self.fluid.sfload(str(soundfont))
                if sfid<0:
                    raise RuntimeError("SoundFont could not be loaded")
                pitched=[p for p in channels if p!=128]
                seats=dict(zip(pitched,(48,60,82,36,91,42,86,64,64))) if role_seating else {}
                for p,c in sf2_channels.items():
                    bank,preset=(128,0) if p==128 else (0,p)
                    if self.fluid.program_select(c,sfid,bank,preset)!=0:
                        raise RuntimeError(f"SoundFont is missing GM program {p}")
                    # Simple orchestral seating by family; no forced stereo widening.
                    if p!=128:
                        from playing import family
                        pan={"strings":45,"brass":80,"winds":70,"bass":64,"keys":58,"guitar":78}.get(family(p),64)
                        self.fluid.cc(c,10,seats.get(p,pan))
            if patches:
                lib=sfizz_library(sfizz_lib)
                for p,patch in patches.items():
                    self.sfz[channels[p]]=SfizzVoice(lib,patch,rate,block,q)
        except BaseException:
            self.delete()
            raise

    def articulate(self,ch,style,can_switch=True):
        if ch in self.sfz:
            voice=self.sfz[ch]
            if not can_switch and style!=voice.style:
                self.deferred_switches+=1
                return
            self.switches+=int(voice.articulate(style))

    def reset_room(self):
        self.room.reset()

    def noteon(self,ch,pitch,velocity):
        if ch in self.sfz:
            self.sfz[ch].noteon(pitch,velocity)
        elif self.fluid is not None:
            self.fluid.noteon(ch,pitch,velocity)

    def noteoff(self,ch,pitch):
        if ch in self.sfz:
            self.sfz[ch].noteoff(pitch)
        elif self.fluid is not None:
            self.fluid.noteoff(ch,pitch)

    def cc(self,ch,number,value):
        if ch in self.sfz:
            if number in self.sfz[ch].patch.expression_cc:
                self.sfz[ch].cc(number,value)
        elif self.fluid is not None and ch!=9 and number==11:
            self.fluid.cc(ch,number,value)

    def all_sounds_off(self,ch):
        if ch in self.sfz:
            self.sfz[ch].reset()
        elif self.fluid is not None:
            self.fluid.all_sounds_off(ch)

    def get_samples(self,frames):
        out=self.buffer[:frames]
        if self.fluid is None:
            out.fill(0.)
        else:
            out[:]=self.np.asarray(self.fluid.get_samples(frames)).reshape(-1,2)
            out*=1/32768.
        for voice in self.sfz.values():
            voice.mix(out,frames)
        self.room.process(out)
        peak=float(self.np.max(self.np.abs(out))) if frames else 0.
        self.peak=max(self.peak,peak)
        if peak>.98:
            self.clipped_blocks+=1
            self.np.clip(out,-.98,.98,out=out)
        return out

    def delete(self):
        for voice in self.sfz.values():
            voice.close()
        self.sfz.clear()
        if self.fluid is not None:
            self.fluid.delete()
            self.fluid=None
