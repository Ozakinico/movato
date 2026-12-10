"""Local model inference; no remote generation API. Download weights once, then execute locally."""
from pathlib import Path
import sys
import re
from events import Event

VENDOR=Path(__file__).resolve().parent/"vendor"
if str(VENDOR) not in sys.path:
    sys.path.insert(0,str(VENDOR))

MODEL="stanford-crfm/music-small-800k"
MODEL_REVISION="290d400b909bdea061c4f364826c5dadb5ad95ba"
# Official Stanford checkpoint contains pytorch_model.bin, not safetensors.
# Load only tensors with torch>=2.6 and disable remote code.
# Do not silently pretend a failed model run was a successful fallback.


class Anticipatory:
    def __init__(self, device="cpu", revision=None, offline=False, cpu_threads=None, precision="float32", bits=0, attention_impl="eager", mlx_cache="concat", mlx_fused=False, mlx_quant_scope='all'):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch=torch
        if device not in ("cpu","mps","mlx"):raise ValueError("unsupported device")
        if precision not in ("float32","float16"):raise ValueError("unsupported precision")
        if bits not in (0,4,8) or (bits and device!="mlx"):raise ValueError("quantization requires MLX")
        if device=="cpu" and precision!="float32":raise ValueError("CPU reference requires float32")
        self.device,self.precision,self.bits=device,precision,bits
        if cpu_threads is not None:
            torch.set_num_threads(cpu_threads)
        revision=revision or MODEL_REVISION
        if not re.fullmatch(r"[0-9a-f]{40}",revision):
            raise ValueError("model revision must be a full SHA-1 commit hash")
        # The pinned checkpoint uses inverse-layer attention scaling. HF 4.49
        # GPT-2 SDPA dispatch does not preserve this option; eager does.
        # SDPA is retained only as an explicit diagnostic reference.
        if attention_impl not in ("eager","sdpa"):raise ValueError("unsupported attention implementation")
        if device=="mlx" and attention_impl!="eager":raise ValueError("MLX follows the checkpoint attention scaling")
        self.attention_impl=attention_impl
        self.mlx_cache=mlx_cache
        if mlx_fused and device!="mlx":raise ValueError("fused path requires MLX")
        self.mlx_fused=mlx_fused
        if mlx_quant_scope!='all' and (device!='mlx' or not bits):raise ValueError('selective quantization requires MLX bits')
        self.mlx_quant_scope=mlx_quant_scope
        if mlx_cache not in ('concat','block') or (device!='mlx' and mlx_cache!='concat'):
            raise ValueError('block cache requires MLX')
        opts=dict(local_files_only=offline,trust_remote_code=False,use_safetensors=False,weights_only=True,revision=revision,attn_implementation=attention_impl)
        base=AutoModelForCausalLM.from_pretrained(MODEL,**opts).eval()
        self.revision=getattr(base.config,"_commit_hash",None) or revision
        if device=="mlx":
            from mlx_decoder import MLXDecoder
            self.model=MLXDecoder(base,precision,bits,cache_mode=mlx_cache,fused=mlx_fused,quant_scope=mlx_quant_scope)
        else:
            self.model=base.to(device=device,dtype=getattr(torch,precision))

    def generate(self, seconds, seed, locked=(), top_p=.92, max_events=384, profile='raw', bpm=108, programs=None, pitch_mask=None, use_cache=True, history=(), history_seconds=0., register=None, articulation=None, tension=None, tonal=None, density=None, flow=None, harmony=(), harmony_programs=(), program_priors=None, fast=True, deadline=None, cancelled=None, role_balance=0., role_targets=None, role_mix=0., phrase_shape=0., speculative=False):
        from anticipation.config import TIME_RESOLUTION, MAX_TIME, MAX_DUR
        from anticipation.vocab import TIME_OFFSET,DUR_OFFSET,NOTE_OFFSET,CONTROL_OFFSET,REST
        from anticipation.sample import generate
        if not 0<seconds<=30 or not 0<top_p<=1 or not 1<=max_events<=1024:
            raise ValueError("seconds 0–30; top_p 0–1; max_events 1–1024")
        self.torch.manual_seed(seed)
        if len(locked)>256:
            raise ValueError('too many locked notes for the initial model context; use a short phrase')
        if not 0<=history_seconds<=12 or seconds+history_seconds>30:
            raise ValueError('history up to 12 seconds; total window up to 30 seconds')
        # History is actual prior audio, not future control. Keep a bounded context.
        origin=round(history_seconds*TIME_RESOLUTION)/TIME_RESOLUTION
        history_tokens=[]
        for n in sorted(history,key=lambda x:x.start)[-128:]:
            if not 0<=n.start<origin:
                continue
            t=min(round(origin*TIME_RESOLUTION)-1,round(n.start*TIME_RESOLUTION))
            d=min(MAX_DUR-1,max(1,round(n.duration*TIME_RESOLUTION)))
            history_tokens.extend([TIME_OFFSET+t,DUR_OFFSET+d,NOTE_OFFSET+n.program*128+n.pitch])
        control=[]
        for n in sorted(locked,key=lambda x:x.start):
            if n.start>=seconds:
                continue
            t=min(MAX_TIME-1,round((n.start+origin)*TIME_RESOLUTION))
            d=min(MAX_DUR-1,max(1,round(n.duration*TIME_RESOLUTION)))
            control.extend([CONTROL_OFFSET+TIME_OFFSET+t,CONTROL_OFFSET+DUR_OFFSET+d,CONTROL_OFFSET+NOTE_OFFSET+n.program*128+n.pitch])
        # Infill conditioning uses the vendored upstream sampler; locked input is
        # separately retained at original precision and velocity in the arranger.
        from guidance import SamplingGuidance
        guidance=SamplingGuidance(profile,bpm,programs,pitch_mask,register=register,articulation=articulation,tension=tension,origin=origin,tonal=tonal,density=density,flow=flow,harmony=harmony,harmony_programs=harmony_programs,program_priors=program_priors,role_balance=role_balance,role_targets=role_targets,role_mix=role_mix,phrase_shape=phrase_shape)
        import time
        started=time.perf_counter()
        stats={}
        with self.torch.inference_mode():
            tokens=generate(self.model,origin,origin+seconds,inputs=history_tokens,controls=control,top_p=top_p,max_events=max_events,guidance=guidance,use_cache=use_cache,fast=fast,stats=stats,deadline=deadline,cancelled=cancelled,speculative=speculative)
        self.last_stats={**stats,'seconds':time.perf_counter()-started,'requested_seconds':seconds}
        output=[]
        for t,d,n in zip(tokens[::3],tokens[1::3],tokens[2::3]):
            if not NOTE_OFFSET<=n<REST:
                continue
            start=(t-TIME_OFFSET-round(origin*TIME_RESOLUTION))/TIME_RESOLUTION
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

    def generate_file(self, output, bars, bpm, seed, profile, programs=(0,32,48), context=()):
        from midigpt import Score,Track,Bar,Note
        from midigpt.inference import GenerationRequest,InferenceConfig,TrackPrompt
        from track_plan import plans,context_events
        if bars not in (4,8):
            raise ValueError("initial MIDI-GPT experiment supports 4 or 8 bars")
        tracks=plans(programs)
        context=tuple(context)
        existing={}
        for program,bar,onset,duration,pitch,velocity in context_events(context,bars,bpm):
            if program not in existing:
                existing[program]=Track(bars=[Bar() for _ in range(bars)],instrument=program,track_type="melodic")
            existing[program].bars[bar].notes.append(Note(pitch=pitch,velocity=velocity,onset_ticks=onset,duration_ticks=duration))
        score=Score(tracks=list(existing.values()),resolution=480,tempo=round(60_000_000/bpm))
        generated_programs=[]
        for i,plan in enumerate(tracks):
            if plan.program in existing:
                continue # a context instrument is held fixed
            tid=len(score.tracks)
            score.tracks.append(Track(bars=[Bar() for _ in range(bars)],instrument=plan.program,track_type="melodic"))
            # Earlier completed tracks become context, not generation targets.
            controls={"pitch_mask":{"shape":{"type":"normal","mean":plan.center,"std":14}}}
            prompts=[TrackPrompt(id=j,bars=[]) for j in range(tid)]
            prompts.append(TrackPrompt(id=tid,bars=list(range(bars)),autoregressive=(tid==0),controls=controls))
            req=GenerationRequest(tracks=prompts,config=InferenceConfig(seed=seed+i,temperature=.95,top_p=.92,model_dim=4,mask_mode="attention",polyphony_hard_limit=plan.max_polyphony,density_hard_limit=8 if profile=="calm" else 16,max_attempts=2))
            score=self.engine.session(score,req).run()
            generated_programs.append(plan.program)
        if not generated_programs:
            raise ValueError("select at least one program not present in the fixed context")
        score.to_midi(str(output))
        return frozenset(generated_programs)
