"""Local model inference; no remote generation API. Download weights once, then execute locally."""
from pathlib import Path
import sys
import time
from events import Event

VENDOR=Path(__file__).resolve().parent/"vendor"
if str(VENDOR) not in sys.path:
    sys.path.insert(0,str(VENDOR))

MODEL="stanford-crfm/music-small-800k"
# Model revision may be explicitly fixed by the caller after verifying files.
# Do not silently pretend a failed model run was a successful fallback.


class Anticipatory:
    def __init__(self, device="cpu", revision=None, offline=False):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch=torch
        opts=dict(local_files_only=offline,trust_remote_code=False,use_safetensors=True)
        if revision:
            opts["revision"]=revision
        self.model=AutoModelForCausalLM.from_pretrained(MODEL,**opts).to(device).eval()
        self.revision=getattr(self.model.config,"_commit_hash",None) or revision

    def generate(self, seconds, seed, locked=(), top_p=.92, max_events=384, profile='raw', bpm=108, programs=None, pitch_mask=None):
        from anticipation.config import TIME_RESOLUTION, MAX_TIME, MAX_DUR
        from anticipation.vocab import TIME_OFFSET,DUR_OFFSET,NOTE_OFFSET,CONTROL_OFFSET,REST
        from anticipation.sample import generate
        if not 0<seconds<=30 or not 0<top_p<=1 or not 1<=max_events<=1024:
            raise ValueError("seconds 0–30; top_p 0–1; max_events 1–1024")
        self.torch.manual_seed(seed)
        if len(locked)>256:
            raise ValueError('too many locked notes for the initial model context; use a short phrase')
        control=[]
        for n in sorted(locked,key=lambda x:x.start):
            if n.start>=seconds:
                continue
            t=min(MAX_TIME-1,round(n.start*TIME_RESOLUTION))
            d=min(MAX_DUR-1,max(1,round(n.duration*TIME_RESOLUTION)))
            control.extend([CONTROL_OFFSET+TIME_OFFSET+t,CONTROL_OFFSET+DUR_OFFSET+d,CONTROL_OFFSET+NOTE_OFFSET+n.program*128+n.pitch])
        # Infill conditioning uses the vendored upstream sampler; locked input is
        # separately retained at original precision and velocity in the arranger.
        from guidance import SamplingGuidance
        guidance=SamplingGuidance(profile,bpm,programs,pitch_mask)
        tokens=generate(self.model,0,seconds,controls=control,top_p=top_p,max_events=max_events,guidance=guidance)
        output=[]
        for t,d,n in zip(tokens[::3],tokens[1::3],tokens[2::3]):
            if not NOTE_OFFSET<=n<REST:
                continue
            start=(t-TIME_OFFSET)/TIME_RESOLUTION
            duration=(d-DUR_OFFSET)/TIME_RESOLUTION
            program,pitch=divmod(n-NOTE_OFFSET,128)
            if 0<=start<seconds and duration>0:
                output.append(Event(start,min(duration,seconds-start),pitch,program,72))
        return output


class MidiGPT:
    """Optional direct, local in-process library. No model code or weights fetched until requested."""
    def __init__(self,checkpoint=None,device="cpu",name="expressive_medium"):
        from midigpt.inference import InferenceEngine
        self.engine=InferenceEngine.from_checkpoint(str(checkpoint),device=device) if checkpoint else InferenceEngine.from_pretrained(name,device=device)

    def generate_file(self, output, bars, bpm, seed, profile, program=0):
        from midigpt import Score,Track,Bar
        from midigpt.inference import GenerationRequest,InferenceConfig,TrackPrompt
        if bars not in (4,8):
            raise ValueError("initial MIDI-GPT experiment supports 4 or 8 bars")
        # Keep this small until checkpoint compatibility and speed are measured.
        # Attributes differ across checkpoints, so no undocumented attribute IDs.
        score=Score(tracks=[Track(bars=[Bar() for _ in range(bars)],instrument=program,track_type="melodic")],resolution=480,tempo=round(60_000_000/bpm))
        req=GenerationRequest(tracks=[TrackPrompt(id=0,bars=list(range(bars)),autoregressive=True)],config=InferenceConfig(seed=seed,temperature=.95,top_p=.92,model_dim=4,mask_mode="attention",polyphony_hard_limit=2 if profile=="calm" else 4))
        result=self.engine.session(score,req).run()
        result.to_midi(str(output))
