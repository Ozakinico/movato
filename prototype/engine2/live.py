"""movato integrated live experiment. Local model + direct SoundFont playback."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from events import Event
from live_controls import Controller, Intent, clamp
from live_plan import Planner
from live_audio import LiveAudio
from playing import plan_playing,ExpressionThrottle
from collections import Counter
from ensembles import PRESETS,select_programs,melody_pitch
from motion import MotionTracker,EndingGesture
from composition import Director,weave_theme
from session import Session
from orchestration import orchestrate
from motion_expression import ExpressionReader,IntentFollower,IndependentExpressionReader,ExpressiveIntentFollower,body_sample,expression_blocked
from camera import scan,discover,choose,open_selected
from camera_names import backend_name,ascii_name,title
from transport import ConductorClock,FermataGesture
from colors import add_colors
from recording import Recorder,validate_output_paths,recording_paths
from calibration import Calibration,conduct_gate
from harmony_plan import plan_harmony
from rhythm import next_slot,align_generated,accompaniment
from guide import draw_targets,panel,performance_panel
from startup import CountStroke,ready_pose,count_point
from coherent import Composer
from live_preset import parse_live_args,intent_snapshot,intent_delta,musical_metrics,trial_task,trial_instruction
from live_music import expressive_render,register_voicing,fit_live_theme,distribute_polyphonic_role
from performer_touch import from_motion,Touch
from performer_pulse import PerformerPulse
from performer_calibration import PerformanceCalibration,RangeProfile

# Preserve and reuse ONLY the motion probe and fallback from movato, not melo.
PHASE1=Path(__file__).resolve().parent.parent/"phase1"
sys.path.append(str(PHASE1))
from core import Strike
from music import Engine, Expression


class Fallback:
    def __init__(self,seed,programs):
        self.engine=Engine(seed)
        self.programs=programs
        self.seed=seed

    def align(self,director):
        key=director.tonal()
        if key is not None and key!=(self.engine.tonic,self.engine.mode):
            index=self.engine.index
            self.engine=Engine(self.seed+index,mode=key[1],tonic=key[0])
            self.engine.index=index
        if director.last:
            lead=[n for n in director.last if n.program==self.programs[0]]
            if lead:
                self.engine.last_pitch=max(lead,key=lambda n:n.end).pitch
            bass=[n for n in director.last if n.program==self.programs[1]]
            if bass:
                pc=max(bass,key=lambda n:n.end).pitch%12
                root=next((i for i in range(7) if self.engine.pc(i)==pc),None)
                if root is not None:
                    self.engine.roots=[root]

    def __call__(self,intent,bars):
        result=[]
        scale=60/intent.bpm
        roles=dict(zip(("melody","bass","harmony"),self.programs))
        for i in range(bars):
            bar=self.engine.generate(Expression(.5*intent.energy+.5*intent.density,intent.register,intent.swing))
            for n in bar.notes:
                if n.role not in roles:
                    continue
                duration=n.duration*scale
                if n.role!='harmony': duration*=.82+.18*intent.flow
                velocity=n.velocity*94*(.8+.4*intent.energy)
                result.append(Event((i*4+n.beat+n.offset)*scale,duration,
                    n.pitch,roles[n.role],max(1,min(127,round(velocity)))))
        return result


def generate(model,req,seed,programs):
    from arrangement import arrange
    from performance import shape_performance,fit_phrase
    raw=model.generate(req.seconds,seed,profile=req.intent.profile,bpm=req.intent.bpm,
        programs=programs,locked=req.theme,tonal=req.tonal,history=req.history,history_seconds=req.history_seconds,
        register=req.intent.register,articulation=req.intent.articulation,
        tension=req.intent.tension,density=req.intent.density,flow=req.intent.flow,
        harmony=req.harmony,harmony_programs=programs[1:3],max_events=160)
    # Internal motif anchors remain intact through shaping. They are not human locks.
    arranged=weave_theme(raw,req.theme,req.intent.profile,len(programs)) if req.theme else arrange(raw,(),req.intent.profile,max_programs=len(programs))
    arranged=orchestrate(arranged,programs,req.intent,theme=req.theme,context=req.history,seconds=req.seconds)
    anchors=set(req.theme)
    shaped=shape_performance([replace(n,locked=True) if n in anchors else n for n in arranged],
        req.intent.bpm,req.intent.profile,req.intent.swing)
    return fit_phrase([replace(n,locked=False) if n.locked and replace(n,locked=False) in anchors else n for n in shaped],req.seconds)


def generate_ideas(model,req,seed,programs):
    # Restrict decoding to one proposed melodic voice. Other parts are composed
    # locally under the single harmonic plan, not independently generated.
    return model.generate(req.seconds,seed,profile=req.intent.profile,bpm=req.intent.bpm,
        programs=programs[:1],tonal=req.tonal,history=req.history,history_seconds=req.history_seconds,
        register=req.intent.register,articulation=req.intent.articulation,tension=req.intent.tension,
        density=req.intent.density,flow=req.intent.flow,max_events=48)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--preset',choices=('adaptive-shape-m2','expressive-m2','embodied-m2'),help='validated baseline or experimental expressive live configuration')
    p.add_argument('--continuous-intent',action='store_true',help='allow small profile crossings without discarding neural phrases')
    p.add_argument('--independent-expression',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--preload-sf2',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--role-seating',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--expressive-render',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--thematic-live',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--performer-touch',action=argparse.BooleanOptionalAction,default=False,help='apply immediate body-controlled dynamics and note articulation')
    p.add_argument('--register-voicing',action=argparse.BooleanOptionalAction,default=False,help='phrase-wide bounded melodic octave response')
    p.add_argument('--responsive-warmup',type=int,default=8)
    p.add_argument('--responsive-min-seconds',type=float,default=1.)
    p.add_argument('--responsive-floor',type=float,default=.65)
    p.add_argument('--responsive-requests',action=argparse.BooleanOptionalAction,default=False,help='experimental: delay submission using measured inference margin')
    p.add_argument('--role-continuity',action=argparse.BooleanOptionalAction,default=False,help='redistribute existing polyphonic notes when the lead is missing')
    p.add_argument('--stroke-sync',action=argparse.BooleanOptionalAction,default=False,help='bounded lead onset response and predicted accents')
    p.add_argument('--pulse-follow',action='store_true',help='follow regular right-hand beats at phrase boundaries')
    p.add_argument('--metronome',action=argparse.BooleanOptionalAction,default=False,help='monitor-only beat click (L toggles)')
    p.add_argument('--performance-ui',action=argparse.BooleanOptionalAction,default=False,help='performer-facing status and intent dashboard')
    p.add_argument('--manual-transport',action='store_true',help='keyboard start/end/hold; gestures still shape musical expression')
    p.add_argument('--ui-language',choices=('ja','en'),help='HUD language; Japanese by default in guided trials')
    p.add_argument('--ui-font',type=Path,help='optional local Japanese TrueType/OpenType font')
    p.add_argument('--guided-trial',action='store_true',help='show movement tasks during a bounded camera trial')
    p.add_argument('--trial-windows',type=int,default=0,help='auto finish after this many sustained scheduled phrases')
    p.add_argument("--soundfont",type=Path)
    p.add_argument("--bank",type=Path,help="optional SFZ patch manifest")
    p.add_argument("--sfizz-lib",type=Path,help="native sfizz 1.2.3 shared library")
    p.add_argument("--quality",choices=("light","balanced","cinematic"),default="light")
    p.add_argument("--max-sfz",type=int,choices=range(1,9),default=3)
    p.add_argument("--device",choices=("cpu","mps","mlx"),default="cpu")
    p.add_argument("--precision",choices=("float32","float16"),default="float32")
    p.add_argument("--context-mode",choices=("rolling","sketch"),default="rolling")
    p.add_argument("--role-balance",type=float,default=0.)
    p.add_argument("--role-mix",type=float,default=0.)
    p.add_argument("--phrase-shape",type=float,default=0.)
    p.add_argument("--speculative-duration",action="store_true")
    p.add_argument("--mlx-quant-scope",choices=("all","mlp","attention","head"),default="all")
    p.add_argument("--mlx-fused",action="store_true")
    p.add_argument("--mlx-cache",choices=("concat","block"),default="concat")
    p.add_argument("--bits",type=int,choices=(0,4,8),default=0,help="experimental MLX weight quantization")
    p.add_argument("--ai-threads",type=int,choices=range(1,9),default=2,help="limit CPU inference threads for live audio")
    p.add_argument("--offline",action="store_true")
    p.add_argument("--fallback-only",action="store_true")
    p.add_argument("--keyboard",action="store_true")
    p.add_argument("--camera",type=int,default=None,help="camera index; if omitted, choose using preview")
    p.add_argument("--list-cameras",action="store_true")
    p.add_argument("--camera-scan",type=int,choices=range(1,17),default=6)
    p.add_argument("--tempo-assist",type=float,default=.75,help="tempo stability assistance 0–1")
    p.add_argument("--gesture-fermata",action="store_true",help="experimental explicit left pinch + open right palm hold")
    p.add_argument("--fixed-phrase-tempo",action="store_true",help="disable live beat retiming for A/B comparison")
    p.add_argument("--basic-expression",action="store_true",help="compare old spread/height mapping")
    p.add_argument("--motion-sensitivity",type=float,default=1.,help="personal range/strike sensitivity (.5–2)")
    p.add_argument("--motion",choices=("lite","full","heavy"),default="full")
    p.add_argument("--no-hands",action="store_true")
    p.add_argument("--preview-width",type=int,choices=(640,960,1280),help="display width only; does not change camera inference resolution")
    p.add_argument("--camera-height",type=int,choices=(480,720,1080),default=720)
    p.add_argument("--seed",type=int,default=None,help="fixed seed for reproducibility; random per performance otherwise")
    p.add_argument("--legacy-composer",action="store_true",help="compare previous whole-phrase replacement architecture")
    p.add_argument('--neural-live',action='store_true',help='experimental deadline-bounded joint model continuation')
    p.add_argument("--bpm",type=int,default=108)
    p.add_argument("--left-cue",action="store_true",help="optional shortcut: left downstroke starts at preset BPM")
    p.add_argument("--tempo-mode",choices=("fixed","follow"),default="fixed")
    p.add_argument("--drums",choices=("auto","manual","off"),default="auto")
    p.add_argument("--free-generated-timing",action=argparse.BooleanOptionalAction,default=False,help="disable generated onset alignment for comparison")
    p.add_argument("--debug-ui",action="store_true")
    p.add_argument("--bars",type=int,choices=(1,2,4),default=None)
    p.add_argument("--ensemble",choices=tuple(PRESETS),default="compact")
    p.add_argument("--programs",nargs="+",type=int,help="3–8 distinct GM programs, lead/bass/comp first")
    p.add_argument("--direct-program",type=int,help="optional separate direct melody program (M toggles mode)")
    p.add_argument("--block",type=int,default=256)
    p.add_argument("--rate",type=int,default=48000)
    p.add_argument("--record",type=Path,help="optional MIDI and dispatched-note JSON recording base path")
    p.add_argument("--log",type=Path,default=Path("auditions/live.json"))
    p.add_argument("--protect-output",action="store_true",help="refuse to overwrite existing session files")
    a=parse_live_args(p)
    try:
        validate_output_paths(a.log,a.record)
        if a.protect_output:
            for path in (a.log,*(recording_paths(a.record) if a.record else ())):
                if path.exists() or path.is_symlink():raise ValueError(f'Output already exists: {path}')
    except ValueError as exc:
        p.error(str(exc))
    a.ui_language=a.ui_language or ('ja' if a.guided_trial else 'en')
    japanese_font=None
    if a.ui_language=='ja' and not a.list_cameras:
        from ui_text import resolve_japanese_font
        try:japanese_font=resolve_japanese_font(a.ui_font)
        except ValueError as exc:p.error(str(exc))
        a.performance_ui=True
    if a.trial_windows<0:p.error('--trial-windows must be nonnegative')
    if not 1<=a.responsive_warmup<=24 or not .35<=a.responsive_min_seconds<=2.:p.error('invalid responsive reserve')
    if a.performer_touch and a.basic_expression:p.error('--performer-touch needs motion expression')
    if not .25<=a.responsive_floor<=1:p.error('responsive floor must be .25–1')
    if (a.thematic_live or a.expressive_render) and not a.neural_live:p.error('expressive neural options require neural live')
    if a.responsive_requests and not a.neural_live:p.error('--responsive-requests requires neural live')
    if a.guided_trial and (a.keyboard or a.trial_windows<8):p.error('--guided-trial requires a camera and at least 8 trial windows')
    if a.guided_trial and a.basic_expression:p.error('--guided-trial uses the motion expression mapping')
    if (a.stroke_sync or a.pulse_follow) and not a.performer_touch:p.error('pulse modes require --performer-touch')
    if a.pulse_follow and (a.guided_trial or a.tempo_mode!='fixed' or a.keyboard):p.error('pulse-follow requires free camera performance and fixed legacy tempo mode')
    if a.guided_trial and a.tempo_mode!='fixed':p.error('--guided-trial requires fixed tempo')
    if a.speculative_duration and (a.device!='mlx' or a.mlx_cache!='block'):p.error('speculation requires MLX block cache')
    if not 0<=a.role_mix<=1 or not 0<=a.phrase_shape<=4:p.error('invalid adaptive guide')
    if not 0<=a.role_balance<=4:p.error('--role-balance must be 0–4')
    if a.bits and a.device!="mlx":p.error("--bits requires --device mlx")
    if a.device=="cpu" and a.precision!="float32":p.error("CPU reference requires float32")
    if a.neural_live and (a.legacy_composer or a.fallback_only):p.error('--neural-live requires the model and is exclusive with legacy composer')
    a.bars=a.bars or (2 if a.neural_live else 1)
    from live_neural import generate_live,bridge
    from live_budget import LiveBudget
    budget=LiveBudget()
    telemetry_at=0.
    interaction_at=0.
    trial_count=0
    trial_finished=False
    trial_cue=None
    import secrets
    run_seed=a.seed if a.seed is not None else secrets.randbits(32)
    if not 0<=a.tempo_assist<=1: p.error('tempo assist must be 0–1')
    if not .5<=a.motion_sensitivity<=2.: p.error('motion sensitivity must be .5–2')
    if a.camera is not None and a.camera<0: p.error('camera index must be nonnegative')
    if a.list_cameras:
        import cv2
        devices=scan(cv2,a.camera_scan)
        for dev in devices: print(f'{dev.label}: {dev.width}x{dev.height} [{backend_name(cv2,dev.backend)}]')
        if not devices: print('No readable camera; check OS permissions or --camera-scan')
        return
    if (a.soundfont is not None and not a.soundfont.is_file()) or not (a.soundfont or a.bank) or not 43<=a.bpm<=210:
        p.error("licensed SF2 and/or SFZ bank and BPM 43–210 required")
    try:
        a.programs=select_programs(a.ensemble,a.programs,a.direct_program)
    except ValueError as exc:
        p.error(str(exc))
    audio_programs=a.programs+((a.direct_program,) if a.direct_program is not None else ())
    from audio_bank import read_bank
    patches=read_bank(a.bank) if a.bank else {}
    import cv2
    import numpy as np
    controller=Controller(a.bpm,a.tempo_assist,a.tempo_mode=='follow',allow_left_cue=a.left_cue)
    planner=Planner(a.bars,continuous_intent=a.continuous_intent,performer_touch=a.performer_touch)
    conductor=ConductorClock()
    pulse=PerformerPulse(follow=a.pulse_follow)
    fermata=FermataGesture()
    calibration=Calibration()
    range_calibration=PerformanceCalibration()
    range_profile=RangeProfile()
    range_status=None
    director=Director(a.programs)
    ending=EndingGesture()
    motion_ms=(0.,0.)
    hand_count=0
    from motion import PinchGate
    pinch_gate=PinchGate()
    reader_cls=IndependentExpressionReader if a.independent_expression else ExpressionReader
    motion_reader=reader_cls(a.motion_sensitivity)
    follower=ExpressiveIntentFollower() if a.independent_expression else IntentFollower()
    last_motion_state=None
    tracking_ok=False
    last_drum=None
    hit_flash={}
    fallback=Fallback(run_seed,a.programs)
    composer=None
    performance_seed=run_seed
    worker=ThreadPoolExecutor(max_workers=1)
    model=None
    loading=None
    future=None
    pending_req=None
    log=[]
    recorder=Recorder() if a.record else None
    cap=pose=None
    camera_device=None
    right,left=Strike(),Strike()
    count_stroke=CountStroke(a.motion_sensitivity)
    hold_until=-1.
    direct_hold_until=-1.
    retry_at=0.
    expression=ExpressionThrottle()
    melody_position=.5
    melody_range=(60,84)
    if a.direct_program in patches:
        melody_range=patches[a.direct_program].playable
    model_status="fallback only" if a.fallback_only else "loading model"
    try:
        if not a.keyboard:
            import mediapipe as mp
            if a.camera is None:
                selected=choose(cv2,discover(cv2,a.camera_scan),a.camera_height)
                if selected is None: return
                camera_device,cap=selected
                a.camera=camera_device.index
            else:
                camera_device,cap=open_selected(cv2,a.camera,a.camera_height)
            print(camera_device.label,flush=True)
            pose=MotionTracker(mp,a.motion,not a.no_hands)
        if not a.fallback_only:
            from models import Anticipatory
            loading=worker.submit(Anticipatory,a.device,None,a.offline,a.ai_threads,a.precision,a.bits,mlx_cache=a.mlx_cache,mlx_fused=a.mlx_fused,mlx_quant_scope=a.mlx_quant_scope)
        with LiveAudio(a.soundfont,audio_programs,a.rate,a.block,quality=a.quality,patches=patches,sfizz_lib=a.sfizz_lib,max_sfz=a.max_sfz,recorder=recorder,preload_sf2=a.preload_sf2,role_seating=a.role_seating,touch_programs=a.programs if a.performer_touch else (),stroke_sync=a.stroke_sync,preserve_grid=not a.free_generated_timing) as audio:
            audio.metronome(a.metronome)
            log.append({"event":"configuration","schema":2,"preset":a.preset,"continuous_intent":a.continuous_intent,"free_generated_timing":a.free_generated_timing,"keyboard":a.keyboard,"bars":a.bars,"bpm":a.bpm,"ensemble":a.ensemble,"programs":list(a.programs),"trial_windows":a.trial_windows,"guided_trial":a.guided_trial,"performance_ui":a.performance_ui,"metronome":a.metronome,"stroke_sync":a.stroke_sync,"role_continuity":a.role_continuity,"pulse_follow":a.pulse_follow,"ui_language":a.ui_language,"manual_transport":a.manual_transport,"responsive_requests":a.responsive_requests,"responsive_floor":a.responsive_floor,"responsive_warmup":a.responsive_warmup,"responsive_min_seconds":a.responsive_min_seconds,"performer_touch":a.performer_touch,"register_voicing":a.register_voicing,"independent_expression":a.independent_expression,"preload_sf2":a.preload_sf2,"role_seating":a.role_seating,"expressive_render":a.expressive_render,"thematic_live":a.thematic_live,"audio_block":a.block,"audio_rate":a.rate,"device":a.device,"precision":a.precision,"mlx_cache":a.mlx_cache,"mlx_fused":a.mlx_fused,"mlx_quant_scope":a.mlx_quant_scope,"context_mode":a.context_mode,"role_balance":a.role_balance,"role_mix":a.role_mix,"phrase_shape":a.phrase_shape,"speculative":a.speculative_duration,"bits":a.bits,"camera":a.camera,"camera_name":camera_device.name if camera_device else None,"camera_backend":camera_device.backend if camera_device else None,"camera_resolution":[camera_device.width,camera_device.height] if camera_device else None,"camera_height_requested":a.camera_height,"preview_width":a.preview_width,"preserve_grid":not a.free_generated_timing,"motion":a.motion,"no_hands":a.no_hands,"expression_mapping":"basic" if a.basic_expression else "motion","audio_quality":a.quality,"tempo_mode":a.tempo_mode,"drums":a.drums,"sfz_programs":[p for p in (*audio_programs,128) if p in patches]})
            session=Session(controller,planner,director,expression,ending,audio,patches,log.append)
            while True:
                hits=[]
                stroke_strength=None
                right_stroke=False
                touch_state=None
                gesture=()
                hold_action=None
                ready=False
                auto_melody=False
                motion_sample=None
                expression_sample=None
                strict_tracking=False
                lm=None
                features=None
                blocked=False
                if controller.state!=last_motion_state:
                    if controller.state not in ('ARMED','COUNT_IN'):
                        count_stroke.reset()
                    motion_reader.reset()
                    follower.reset()
                    conductor.reset()
                    pulse.reset()
                    fermata.reset()
                    last_motion_state=controller.state
                now=time.monotonic()
                observed_at=now
                if a.keyboard:
                    image=np.zeros((480,640,3),dtype=np.uint8)
                    tracking_ok=True
                    if controller.state not in ("ENDING","RELEASING"):
                        controller.update(now,True)
                else:
                    ok,image=cap.read()
                    now=time.monotonic()
                    observed_at=now  # capture read completion; excludes camera exposure/buffering
                    if not ok:
                        log.append({'error':'camera_read_failed','time':now})
                        break
                    lm_result,hand_result,hands,pose_ms,hand_ms=pose.process(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),now)
                    motion_ms=(pose_ms,hand_ms)
                    hand_count=len(hands)
                    lm=lm_result.pose_landmarks.landmark if lm_result.pose_landmarks else None
                    motion_sample=body_sample(lm,image.shape[1]/image.shape[0],hands,allow_partial=True)
                    tracked=motion_sample is not None
                    strict_tracking=tracked
                    expression_sample=body_sample(lm,image.shape[1]/image.shape[0],hands,allow_partial=True,shoulder_visibility=.60,wrist_visibility=.50) if a.independent_expression else motion_sample
                    tracking_ok=expression_sample is not None
                    ready=gate=False
                    spread,height=controller.intent.energy,controller.intent.register
                    if tracked:
                        scale=max(.08,abs(lm[11].x-lm[12].x))
                        sy=(lm[11].y+lm[12].y)/2
                        sx=(lm[11].x+lm[12].x)/2
                        # Mirror camera horizontal axis; chromatic pitch, explicit trigger.
                        finger_x=hands["right"].index[0]/(image.shape[1]/image.shape[0]) if "right" in hands else lm[16].x if motion_sample.right is not None else sx
                        auto_melody=pinch_gate.update(now,hands['right'].pinch if 'right' in hands else None) and a.direct_program is not None and motion_sample.right is not None
                        melody_position=clamp(.5+(sx-finger_x)/(3*scale))
                        both_wrists=motion_sample.left is not None and motion_sample.right is not None
                        ready=ready_pose(motion_sample)
                        gate=conduct_gate(motion_sample.left is not None,
                            lm[15].y<sy-.2*scale and abs(lm[15].x-lm[11].x)>.55*scale,
                            controller.conducting)
                        for hand,detector,i in (("right",right,16),("left",left,15)):
                            # Use the torso-relative downward axis with a fixed legacy
                            # sensitivity scale, independent of actual camera aspect.
                            point=motion_sample.right if hand=='right' else motion_sample.left
                            strength=detector.update(now,point[1]*(4/3)*a.motion_sensitivity) if point is not None else detector.update(now,0,False)
                            if strength is not None and (controller.state=='PERFORMING' or (hand=='left' and a.left_cue and controller.state=='ARMED')):
                                hits.append((hand,strength))
                        if controller.state in ('ARMED','COUNT_IN'):
                            point,source=count_point(lm,image.shape[1]/image.shape[0],motion_sample,hands)
                            if count_stroke.update(now,point,source):
                                hits.append(('right',.8))
                        if a.performer_touch and controller.state=='PERFORMING' and hits and not auto_melody and a.drums=='off':
                            stroke_strength=max(strength for _,strength in hits)
                            right_stroke=any(hand=='right' for hand,_ in hits)
                        if a.guided_trial or (a.performer_touch and a.drums=='off' and not controller.tempo_dynamic and not auto_melody and controller.state=='PERFORMING'):
                            hits=[]
                        if hits:
                            hold_until=now+.23
                        if any(hand=='left' or not (controller.mode=='conduct' or (controller.mode=='auto' and controller.tempo_dynamic and controller.conducting)) for hand,_ in hits):
                            direct_hold_until=now+.10
                        if both_wrists and now>=hold_until:
                            spread=clamp((abs(lm[15].x-lm[16].x)/scale-.8)/2.5)
                            height=clamp(.5+(sy-(lm[15].y+lm[16].y)/2)/scale*.45)
                        both=both_wrists and len(hands)==2
                        if not (a.guided_trial or a.manual_transport) and controller.state in ("PERFORMING","ENDING"):
                            gesture=ending.update(now,both,abs(lm[15].x-lm[16].x)/scale,
                                hands["left"].openness if both else 0.,hands["right"].openness if both else 0.,
                                level=all(abs(lm[i].y-sy)<1.1*scale for i in (15,16)))
                        if not (a.guided_trial or a.manual_transport) and a.gesture_fermata and controller.state=='PERFORMING' and both and not gesture:
                            hold_action=fermata.update(now,hands['left'].pinch,hands['right'].openness,
                                level=abs(motion_sample.left[1])<.8)
                            if fermata.active or fermata.since is not None:
                                hits=[item for item in hits if item[0]!='left']
                        elif a.gesture_fermata:
                            fermata.update(now,None,None)
                        if a.basic_expression and controller.state=="PERFORMING" and gate and "right" in hands and not hits:
                            v=controller.intent
                            controller.intent=replace(v,articulation=.9*v.articulation+.1*(1-hands["right"].openness))
                        if not a.stroke_sync:pose.draw(image,lm_result,hand_result)
                    else:
                        if not a.stroke_sync and a.independent_expression and expression_sample is not None:pose.draw(image,lm_result,hand_result)
                        count_stroke.update(now,None)
                        right.update(now,0,False)
                        left.update(now,0,False)
                        pinch_gate.reset()
                        conductor.reset()
                        fermata.update(now,None,None)
                        if not a.independent_expression:
                            motion_reader.reset()
                            follower.reset()
                    if not (a.guided_trial or a.manual_transport) and not tracked and controller.state in ("PERFORMING","ENDING"):
                        gesture=ending.update(now,False,0.,0.,0.)
                    if range_calibration.active:
                        sample_features=motion_reader.update(now,expression_sample)
                        result=range_calibration.update(now,sample_features,bool(expression_sample and expression_sample.left is not None and expression_sample.right is not None))
                        hits=[];gesture=();ready=False;gate=False
                        right,left=Strike(),Strike()
                        count_stroke.reset()
                        session.rearm_block=True
                        if result is not None:
                            range_profile=result if result.axes else range_profile
                            range_status='success' if result.axes else 'insufficient'
                            log.append({'event':'performer_calibration','success':bool(result.axes),'axes':list(result.axes),'time':now})
                            motion_reader.reset();follower.reset()
                    elif calibration.active:
                        result=calibration.update(now,motion_sample)
                        hits=[];gesture=();ready=False
                        right,left=Strike(),Strike()
                        count_stroke.reset()
                        session.rearm_block=True
                        if result is not None:
                            success,gain=result
                            if success:
                                a.motion_sensitivity=gain
                                count_stroke=CountStroke(gain)
                                motion_reader=reader_cls(gain)
                            log.append({'calibration_success':success,'sensitivity':a.motion_sensitivity})
                            print('Calibration', 'OK' if success else 'insufficient movement', a.motion_sensitivity)
                    elif session.rearm_block and tracked and motion_sample.left is not None and motion_sample.right is not None and not ready:
                        session.rearm_block=False
                    if controller.state not in ("ENDING","RELEASING"):
                        controller.update(now,tracked,ready and not session.rearm_block and not (a.guided_trial or a.manual_transport),
                            spread if a.basic_expression else None,height if a.basic_expression else None,gate)
                        if not a.basic_expression and controller.state=='PERFORMING':
                            # Keep observing smooth trajectories through regular conducting.
                            # Direct strokes briefly freeze intent, not the feature history.
                            features=motion_reader.update(now,expression_sample,excluded=bool(gesture) or auto_melody)
                            if a.performer_touch:features=range_profile.apply(features)
                            blocked=expression_blocked(now,direct_hold_until,gesture,auto_melody)
                            controller.intent=follower.update(now,controller.intent,None if blocked else features)
                    if not a.stroke_sync:image=cv2.flip(image,1)
                now=time.monotonic()
                budget.observe(now)
                if now>=interaction_at and controller.state=='PERFORMING':
                    log.append({'interaction_sample':{'tracked':tracking_ok,'strict_tracked':strict_tracking,'visible_arms':sum(p is not None for p in (expression_sample.left,expression_sample.right)) if expression_sample else 0,'held':session.held,'intent':intent_snapshot(controller.intent),
                        'features':vars(features) if features is not None else None,'expression_blocked':blocked,'trial_task':trial_cue[0] if trial_cue else None},'time':now,'epoch':planner.epoch})
                    interaction_at=now+.2
                if now>=telemetry_at:
                    log.append({'performance_sample':budget.telemetry(),'time':now,
                        'state':controller.state,'held':session.held,'tracked':tracking_ok,'pose_ms':motion_ms[0],'hand_ms':motion_ms[1],'hand_count':hand_count,'audio_flags':audio.flags,'late_events':audio.scheduler.late,
                        'callback_load':audio.callback_load,'callback_peak':audio.callback_peak,**audio.callback_diagnostics()})
                    telemetry_at=now+1.
                if hold_action=='hold' and not gesture:
                    if not session.hold(now,'gesture'): fermata.reset()
                elif hold_action=='resume' and session.hold_owner=='gesture':
                    session.unhold(now)
                session.tick(now,gesture)
                if a.stroke_sync or a.pulse_follow:
                    if session.held or not tracking_ok or controller.state!='PERFORMING' or blocked or auto_melody:
                        pulse.reset()
                    elif right_stroke and features is not None:
                        if pulse.tap(observed_at,controller.intent.bpm):
                            log.append({'event':'pulse_observation','time':now,'observation_time':observed_at,**pulse.status(now)})
                # In responsive mode, submit motion before expensive planning/rendering.
                if a.stroke_sync and controller.state=='PERFORMING':
                    touch_state=(Touch(controller.intent.energy,controller.intent.register,controller.intent.density,controller.intent.articulation) if a.keyboard else from_motion(controller.intent,features)) if not blocked and not session.held else None
                    if touch_state is not None:budget.observe_control_submit(time.monotonic()-observed_at)
                    audio.performer_control(observed_at,touch_state,stroke_strength if touch_state is not None else None,prediction=pulse.prediction(now))
                if a.stroke_sync and not a.keyboard:
                    if strict_tracking or (a.independent_expression and expression_sample is not None):pose.draw(image,lm_result,hand_result)
                    image=cv2.flip(image,1)
                if loading is not None and loading.done():
                    try:
                        model=loading.result()
                        model_status="model ready"
                        print('MODEL READY - press Enter to start at preset BPM',flush=True)
                    except Exception as exc:
                        model_status="MODEL LOAD FAILED"
                        log.append({"error":repr(exc)})
                        print(model_status,exc)
                    loading=None
                if future is not None and future.done():
                    try:
                        result=future.result()
                        if a.neural_live:
                            notes,stats=result
                        else:notes=result
                        accepted=planner.complete(pending_req,notes)
                        if a.neural_live:
                            budget.observe_inference(stats.get('worker_seconds',0.),pending_req.seconds,accepted and stats.get('deadline_met',False))
                            log.append({'neural_inference':stats,'time':now,'sequence':pending_req.sequence,'epoch':pending_req.epoch,
                                'accepted':accepted,'completion_reason':planner.last_complete_reason})
                        model_status="model ready" if accepted else "model result discarded"
                    except Exception as exc:
                        planner.fail(pending_req)
                        budget.reset_inference()
                        retry_at=time.monotonic()+2.
                        model_status="MODEL GENERATION FAILED"
                        log.append({"error":repr(exc),"time":now,"epoch":pending_req.epoch,"sequence":pending_req.sequence})
                        print(model_status,exc)
                    future=None
                    pending_req=None
                def hit(hand,strength):
                    nonlocal last_drum
                    if controller.state in ("ENDING","RELEASING"):
                        return
                    old_bpm=controller.intent.bpm
                    old_count=len(controller.taps)
                    result=controller.hit(now,hand,melody_gate=auto_melody)
                    if len(controller.taps)>old_count:
                        hit_flash[hand]=now
                        log.append({'count':len(controller.taps),'time':now,'bpm':controller.intent.bpm})
                    if result=='beat' and session.held:
                        controller.intent=replace(controller.intent,bpm=old_bpm)
                        controller.tempo_assist.reset()
                        return
                    if result=="beat" and controller.tempo_dynamic and not a.fixed_phrase_tempo:
                        warp=conductor.tap(now,planner.beat_grid(),controller.intent.bpm)
                        if warp is not None:
                            audio.retime(warp)
                            planner.retime(warp)
                            log.append({"rubato":warp.ratio,"time":now,"phase_error":conductor.error})
                    elif result in ("kick","snare"):
                        pitch=36 if result=="kick" else 38
                        vel=round(35+80*strength)
                        if hand=='right': conductor.reset()
                        if a.drums=='off' or session.held:
                            return
                        target=next_slot((planner.previous,planner.current),now,lead=audio.schedule_lead(),future_intent=controller.intent)
                        if target is None: return
                        duration=min(.10,9/controller.intent.bpm)
                        audio.schedule(target,Event(0,duration,pitch,128,vel,True))
                        planner.direct_hit(target,pitch,vel,duration=duration,quantized=True)
                        last_drum=(now,result,target)
                        hit_flash[hand]=now
                        log.append({"direct":result,"time":now,"scheduled":target,"delay":target-now,"velocity":vel})
                    elif result=="melody" and a.direct_program is not None:
                        conductor.reset()
                        pitch=melody_pitch(melody_position,*melody_range)
                        vel=round(35+80*strength)
                        duration=min(.6,30/controller.intent.bpm)
                        audio.direct(pitch,a.direct_program,vel,duration)
                        planner.direct_hit(now,pitch,vel,a.direct_program,duration)
                        log.append({"direct":"melody","time":now,"pitch":pitch,"velocity":vel,"duration":duration,"program":a.direct_program})
                controller.tick(now)
                # Right-hand count has precedence when both downstrokes are seen together.
                if controller.state=="ARMED" and any(h=="right" for h,_ in hits):
                    hits=[item for item in hits if item[0]=="right"]
                if not gesture and controller.state not in ("ENDING","RELEASING") and (not a.manual_transport or controller.state=='PERFORMING'):
                    for hand,strength in hits:
                        hit(hand,strength)
                # Schedule once the fourth tap commits the cue. A subsequent brief
                # tracking dropout does not cancel the explicit start.
                if controller.state in ("SCHEDULED","PERFORMING"):
                    if a.preset and model is None and planner.boundary is None:
                        # Do not schedule a test performance against an unloaded model.
                        controller.reset()
                        continue
                    if planner.boundary is None:
                        planner.begin(controller.deadline)
                        performance_seed=a.seed if a.seed is not None else secrets.randbits(32)
                        fallback=Fallback(performance_seed,a.programs)
                        composer=Composer(performance_seed,a.programs,controller.intent.bpm)
                        trial_count=0
                        trial_finished=False
                        trial_cue=None
                        budget.reset_inference()
                        log.append({'epoch':planner.epoch,'time':now,'composer':'neural-live' if a.neural_live else 'legacy' if a.legacy_composer else 'coherent','seed':performance_seed,'bpm':controller.intent.bpm,'tonal':composer.tonal()})
                    planner.advance(now,director)
                    lookahead=budget.lookahead(audio.schedule_lead()) if a.neural_live else min(.32,max(.24,audio.schedule_lead()+.12))
                    if not trial_finished and planner.due(now,lookahead):
                        if a.pulse_follow and not session.held:
                            old_bpm=controller.intent.bpm
                            new_bpm=pulse.next_bpm(now,old_bpm)
                            if new_bpm!=old_bpm:
                                controller.intent=replace(controller.intent,bpm=new_bpm)
                                log.append({'event':'pulse_tempo','time':now,'origin':planner.boundary,'old_bpm':old_bpm,'bpm':new_bpm,**pulse.status(now)})
                        if a.neural_live:
                            prior=planner.current
                            phrase=planner.take(now,controller.intent,lambda *_:(),director,lookahead=lookahead)
                            theme=()
                            if phrase.source=='model':
                                notes=phrase.notes
                            else:
                                if planner.last_take_reason=='not_ready':budget.reset_inference()
                                notes=bridge(prior,phrase.intent,planner.bars,a.programs)
                                if notes:phrase=replace(phrase,source='bridge')
                                else:notes=composer.compose(phrase.intent,planner.bars,())
                        elif a.legacy_composer:
                            fallback.align(director)
                            phrase=planner.take(now,controller.intent,fallback,director,lookahead=lookahead)
                            theme=director.recall(phrase.intent,phrase.seconds) if phrase.source=="fallback" else ()
                            notes=weave_theme(phrase.notes,theme,phrase.intent.profile,len(a.programs)) if theme else phrase.notes
                            if phrase.source=='fallback':
                                notes=add_colors(notes,a.programs,phrase.intent,phrase.seconds)
                                notes=orchestrate(notes,a.programs,phrase.intent,theme=theme,context=planner.history,seconds=phrase.seconds)
                        else:
                            # One composer advances once per phrase, whether neural ideas arrive or not.
                            phrase=planner.take(now,controller.intent,lambda *_:(),director,lookahead=lookahead)
                            theme=()
                            proposed=phrase.notes if phrase.source=='model' else ()
                            notes=composer.compose(phrase.intent,planner.bars,proposed)
                            if phrase.source=='model' and not composer.used_model:
                                planner.model_phrases-=1
                                planner.fallback_phrases+=1
                                phrase=replace(phrase,source='fallback',request=None)
                            director.key=composer.tonal()
                            phrase=replace(phrase,request=None)
                        raw_metrics=musical_metrics(notes,phrase.seconds,a.programs)
                        octave_shift=0
                        # Planner.take rescales generated material when tempo changes.
                        # Protect the recalled motif in the same time coordinates.
                        rendered_theme=tuple(replace(n,start=n.start*phrase.seconds/phrase.request.seconds,duration=n.duration*phrase.seconds/phrase.request.seconds) for n in phrase.request.theme) if phrase.request else ()
                        role_edits=0
                        if a.role_continuity and phrase.source=='model':
                            notes,role_edits=distribute_polyphonic_role(notes,a.programs,theme=rendered_theme,patches=patches)
                        if a.register_voicing and phrase.source=='model':
                            notes,octave_shift=register_voicing(notes,a.programs,phrase.intent,theme=rendered_theme,patches=patches)
                        render_edits={}
                        if a.expressive_render and phrase.source=='model':
                            notes,render_edits=expressive_render(notes,a.programs,phrase.intent,phrase.seconds,section=director.state,
                                harmony=phrase.request.harmony if phrase.request else (),theme=rendered_theme)
                        if a.register_voicing:render_edits["lead_octave_shift"]=octave_shift
                        if a.role_continuity:render_edits["role_redistributed"]=role_edits
                        if not a.free_generated_timing:
                            notes=align_generated(notes,phrase)
                        played=plan_playing(notes,phrase.intent,patches,approximate=not a.neural_live)
                        if a.drums=='auto':
                            from playing import Played
                            played=list(played)+[Played(n,None) for n in accompaniment(phrase,a.ensemble)]
                        if theme:
                            phrase=replace(phrase,recall=theme)
                        for item in played:
                            n=item.note
                            audio.schedule(phrase.origin+n.start,n,item.style)
                        for beat,beat_time in enumerate(phrase.beats[:-1]):
                            audio.schedule_beat(beat_time,accent=beat%4==0)
                        # Future context uses the actual scheduled notes after range fitting.
                        planner.current=replace(phrase,notes=tuple(x.note for x in played))
                        trial_count+=1
                        if a.guided_trial:
                            task=trial_instruction(trial_task(trial_count-1,a.trial_windows),a.ui_language,embodied=a.performer_touch)
                            if task!=trial_cue:
                                trial_cue=task
                                log.append({'trial_task':task[0],'prompt':task[1],'time':now,'scheduled_origin':phrase.origin,'window':trial_count-1,'epoch':planner.epoch})
                        log.append({"phrase":phrase.source,"trial_task":trial_cue[0] if trial_cue else None,"sequence":phrase.request.sequence if phrase.request else None,
                            "request_epoch":phrase.request.epoch if phrase.request else None,"planner_reason":planner.last_take_reason,
                            "requested_intent":intent_snapshot(phrase.request.intent) if phrase.request else None,
                            "intent_delta":intent_delta(phrase.request.intent,phrase.intent) if phrase.request else None,
                            "raw_music":raw_metrics,"render_edits":render_edits,"scheduled_music":musical_metrics(tuple(x.note for x in played),phrase.seconds,a.programs),"origin":phrase.origin,"time":now,
                            "seconds":phrase.seconds,"epoch":planner.epoch,"lookahead":lookahead,"intent":vars(phrase.intent),"notes":len(played),
                            "articulations":dict(Counter(x.style for x in played)), "form":director.state,"tonal":director.tonal(),"theme_return":bool(theme or (phrase.request and phrase.request.theme))})
                    if a.trial_windows and trial_count>=a.trial_windows+1:
                        trial_finished=True
                    if not trial_finished and model is not None and future is None and time.monotonic()>=retry_at:
                        # Do not launch work for a boundary already too close.
                        remaining=planner.boundary-now
                        request_lead=budget.request_lead(planner.duration(controller.intent),lookahead,floor=a.responsive_floor,warmup=a.responsive_warmup,min_seconds=a.responsive_min_seconds) if a.responsive_requests else None
                        within_request_window=request_lead is None or remaining<=request_lead
                        req=planner.request(controller.intent,forecast=a.neural_live,now=now) if not a.neural_live or (remaining>lookahead+.12 and within_request_window and not (a.performer_touch and planner.current is None)) else None
                        if req is not None:
                            theme=director.recall(req.intent,req.seconds)
                            if a.performer_touch:theme=fit_live_theme(theme,req.seconds,req.intent.bpm)
                            key=director.tonal() if a.legacy_composer or a.neural_live else composer.tonal()
                            req=replace(req,theme=theme if a.legacy_composer or a.thematic_live else (),tonal=key,harmony=plan_harmony(key,req.history,theme,req.intent,req.seconds,a.programs) if a.legacy_composer or a.thematic_live else ())
                            planner.pending=req
                            pending_req=req
                            if a.neural_live:
                                log.append({'neural_request':{'intent':intent_snapshot(req.intent),'seconds':req.seconds,'target':req.target,'history_notes':len(req.history),'deadline':req.target-lookahead,'planned_request_lead':request_lead,'observed_trial_task':trial_cue[0] if trial_cue else None},'epoch':req.epoch,'sequence':req.sequence,'time':now})
                                epoch=req.epoch
                                future=worker.submit(generate_live,model,req,(performance_seed+req.sequence)%2**32,tuple(a.programs),req.target-lookahead,lambda epoch=epoch,target=req.target:planner.epoch!=epoch or planner.boundary is None or abs(planner.boundary-target)>.12,context_mode=a.context_mode,balance=a.role_balance,role_mix=a.role_mix,phrase_shape=a.phrase_shape,speculative=a.speculative_duration)
                            else:future=worker.submit(generate if a.legacy_composer else generate_ideas,model,req,(performance_seed+req.sequence)%2**32,tuple(a.programs))
                            model_status="generating"
                    controller.tick(time.monotonic())
                    if controller.state=="PERFORMING" and a.performer_touch:
                        touch_state=(Touch(controller.intent.energy,controller.intent.register,controller.intent.density,controller.intent.articulation) if a.keyboard else from_motion(controller.intent,features)) if not blocked and not session.held else None
                        # Use the camera observation clock, not a fictitious acoustic timestamp.
                        if not a.stroke_sync:
                            if touch_state is not None:budget.observe_control_submit(time.monotonic()-observed_at)
                            audio.performer_control(observed_at,touch_state,stroke_strength if touch_state is not None else None)
                        if stroke_strength is not None and touch_state is not None:
                            log.append({'performer_stroke':stroke_strength,'time':now,'observation_time':observed_at,'epoch':planner.epoch,'trial_task':trial_cue[0] if trial_cue else None})
                    elif controller.state=="PERFORMING":
                        values=expression.update(now,controller.intent)
                        if values is not None:
                            audio.expression(values,exclude=(a.direct_program,))
                            log.append({'expression_command':{'cc1':values[0],'cc11':values[1]},'time':now,'epoch':planner.epoch})
                elif planner.boundary is not None and controller.state not in ("ENDING","RELEASING"):
                    session.reset()
                v=controller.intent
                if recorder is not None:
                    recorder.drain()
                    recorder.observe(now,v,controller.state)
                lines=[f"movato / live engine2  {'FERMATA' if session.held else controller.state}  {len(controller.taps)}/4",
                    f"BPM {v.bpm:d} {controller.tempo_assist.state(now,v.bpm)} | {v.profile} | energy {v.energy:.2f} | register {v.register:.2f}",
                    f"Input {controller.mode} / {'melody' if controller.mode=='melody' or (controller.mode=='auto' and auto_melody) else 'conducting' if controller.mode=='conduct' or (controller.mode=='auto' and controller.tempo_dynamic and controller.conducting) else 'drums'}",
                    f"Model {model_status} | AI {planner.model_phrases} | fallback {planner.fallback_phrases}",
                    f"Playing {planner.active_at(now).source if planner.active_at(now) else '-'} | flags {audio.flags} | late {audio.scheduler.late}",
                    f"Audio {a.quality} | callback {100*audio.callback_load:.0f}% | peak {audio.synth.peak:.2f}",
                    f"Camera {a.camera if not a.keyboard else 'keyboard'} | {ascii_name(camera_device.name) if camera_device and camera_device.name else 'Name unavailable' if not a.keyboard else '-'}",
                    f"{image.shape[1]}x{image.shape[0]} | {'TRACKED' if tracking_ok else 'HOLD'}",
                    f"Motion {a.motion} | hands {hand_count}/2 | pose {motion_ms[0]:.0f}ms hand {motion_ms[1]:.0f}ms",
                    f"Density {v.density:.2f} | flow {v.flow:.2f} | tension {v.tension:.2f} | articulation {v.articulation:.2f} | presence {v.presence:.2f}",
                    f"Calibration: move comfortably (K) | sensitivity {a.motion_sensitivity:.2f}" if calibration.active else f"Sensitivity {a.motion_sensitivity:.2f} | K calibrate in standby",
                    f"Form {director.state} | bars {director.bars:.1f} | V hold/resume | E prepare X release",
                    "A arm | SPACE kick/count | S snare/left cue | C roles | R reset | Q quit" if a.keyboard else
                    "Raise hands; 4 right taps | C roles | R reset | Q quit"]
                input_role=('melody' if controller.mode=='melody' or (controller.mode=='auto' and auto_melody) else
                    'conduct' if controller.mode=='conduct' or (controller.mode=='auto' and controller.tempo_dynamic and controller.conducting) else 'drums')
                if not a.keyboard and not (a.guided_trial or a.manual_transport):
                    draw_targets(cv2,image,lm,controller.state,tuple(h for h,t in hit_flash.items() if now-t<.18),input_role,a.drums,count_stroke)
                status=f"{'TRACKED' if tracking_ok else 'CHECK CAMERA / HANDS'} | {model_status} | AI phrases {planner.model_phrases}"
                if a.trial_windows and trial_count:
                    status=f"Trial {min(a.trial_windows,max(0,trial_count-1))}/{a.trial_windows} | "+(trial_cue[1] if trial_cue else model_status)
                    lines.append(status)
                if a.performance_ui:
                    trial=(f"{min(a.trial_windows,max(0,trial_count-1))}/{a.trial_windows}",trial_cue[1] if trial_cue else ('自由演奏' if japanese_font else 'Free performance')) if a.trial_windows and trial_count else None
                    display=performance_panel(cv2,image,controller,planner,now,session.held,tracked=tracking_ok,
                        usable=features is not None and not blocked,arms=None if a.keyboard else sum(p is not None for p in (expression_sample.left,expression_sample.right)) if expression_sample else 0,
                        model_status=model_status,model_ready=model is not None or a.fallback_only,trial=trial,
                        debug=a.debug_ui,details=lines,guided=a.guided_trial,manual=a.manual_transport,japanese_font=japanese_font,performer_state=touch_state,performer_mode=a.performer_touch,
                         calibration_prompt=range_calibration.prompt(now,japanese_font is not None),calibration_status=range_status,calibrated_axes=range_profile.axes,output_feedback=audio.scheduler.touch_feedback,metronome=a.metronome,pulse_status=pulse.status(now) if (a.stroke_sync or a.pulse_follow) else None,pulse_follow=a.pulse_follow,preview_width=a.preview_width)
                else:
                    display=panel(cv2,image,controller,planner,now,session.held,a.drums,last_drum,
                        status,a.debug_ui,lines,input_role,session.rearm_block,count_stroke,guided=a.guided_trial)
                cv2.imshow("movato / integrated live",display)
                if camera_device: title(cv2,"movato / integrated live","movato / "+camera_device.label)
                key=cv2.waitKey(1)&255
                completed_trial=trial_finished and not session.held and planner.boundary is not None and now>=planner.boundary+max(.05,audio.schedule_lead())
                if key in (ord("q"),27) or completed_trial:
                    log.append({"event":"session_end","control_submit":budget.control_telemetry(),"trial_finished":completed_trial,"time":now,"audio_flags":audio.flags,"callback_peak":audio.callback_peak,**audio.callback_diagnostics(),"audio_peak":audio.synth.peak,"clipped_blocks":audio.synth.clipped_blocks,"articulation_switches":audio.synth.switches,"deferred_switches":audio.synth.deferred_switches,"late_events":audio.scheduler.late})
                    break
                if key==ord("z"): a.debug_ui=not a.debug_ui
                if key==ord("l"):
                    a.metronome=not a.metronome
                    audio.metronome(a.metronome)
                    log.append({"event":"metronome","enabled":a.metronome,"time":now})
                if not a.guided_trial and not a.pulse_follow and key==ord("t") and controller.state=="STANDBY":
                    controller.tempo_dynamic=not controller.tempo_dynamic
                    log.append({'tempo_mode':'follow' if controller.tempo_dynamic else 'fixed','time':now})
                    controller.tempo_assist.reset()
                    conductor.reset()
                if not a.guided_trial and key==ord("y") and controller.state=="STANDBY":
                    a.drums={"auto":"manual","manual":"off","off":"auto"}[a.drums]
                    log.append({"drums":a.drums,"time":now})
                if key==ord("k") and not a.keyboard and controller.state=="STANDBY":
                    if a.performer_touch:
                        if range_calibration.active:
                            range_calibration.cancel();range_status=None
                        else:
                            range_calibration.begin(time.monotonic());range_status=None
                        motion_reader.reset();follower.reset()
                    else:calibration.begin(time.monotonic())
                    controller.reset()
                    session.rearm_block=True
                if not a.guided_trial and key==ord("v"):
                    if session.held: session.unhold(time.monotonic())
                    else: session.hold(time.monotonic())
                if not a.guided_trial and key==ord("e"):
                    if controller.state=="ENDING": session.cancel(time.monotonic())
                    else: session.prepare(time.monotonic())
                if not a.guided_trial and key==ord("x"):
                    session.cutoff(time.monotonic())
                if not a.guided_trial and key==ord("r"):
                    trial_count=0
                    trial_finished=False
                    trial_cue=None
                    budget.reset_inference()
                    log.append({'event':'reset','time':now,'epoch':planner.epoch})
                    direct_hold_until=hold_until=-1.
                    session.reset()
                    last_drum=None
                    hit_flash.clear()
                    conductor.reset()
                    pulse.reset()
                    fermata.reset()
                    right,left=Strike(),Strike()
                    count_stroke.reset()
                    pinch_gate.reset()
                    motion_reader.reset()
                    follower.reset()
                if not a.guided_trial and key==ord("c"):
                    controller.set_mode({"auto":"conduct","conduct":"drums","drums":"auto","melody":"auto"}[controller.mode])
                if not a.guided_trial and key==ord("m") and a.direct_program is not None:
                    controller.set_mode("auto" if controller.mode=="melody" else "melody")
                if a.keyboard and key in (ord("["),ord("]")):
                    melody_position=clamp(melody_position+(1 if key==ord("]") else -1)/max(1,melody_range[1]-melody_range[0]))
                if not (a.guided_trial or a.manual_transport) and key==ord('a') and controller.state=='STANDBY' and not calibration.active and not range_calibration.active:
                    session.rearm_block=False
                    controller.arm(time.monotonic())
                if key in (10,13) and not calibration.active and not range_calibration.active:
                    now=time.monotonic()
                    if (not (a.preset or a.guided_trial) or model is not None) and controller.start_preset(now):
                        session.rearm_block=False
                        log.append({'start':'preset','bpm':controller.intent.bpm,'time':now})
                if not (a.guided_trial or a.manual_transport) and key==32 and not calibration.active and not range_calibration.active and (a.keyboard or controller.state in ('STANDBY','ARMED','COUNT_IN')):
                    now=time.monotonic()
                    if controller.state=='STANDBY':
                        session.rearm_block=False
                        controller.arm(now)
                    hit('right',.8)
                if a.keyboard:
                    now=time.monotonic()
                    controller.tick(now)
                    if key==ord("s") and (not a.manual_transport or controller.state=='PERFORMING'):
                        hit("left",.8)
                    if key in (ord("1"),ord("2"),ord("3")):
                        controller.intent=replace(controller.intent,energy={ord("1"):.15,ord("2"):.5,ord("3"):.9}[key])
                # These independent debug controls are also available with a camera.
                v=controller.intent
                if not a.guided_trial and key in (ord("h"),ord("j")):
                    controller.intent=replace(v,register=clamp(v.register+(.1 if key==ord("h") else -.1)))
                if not a.guided_trial and key in (ord("u"),ord("i")):
                    controller.intent=replace(v,tension=clamp(v.tension+(.1 if key==ord("u") else -.1)))
                if not a.guided_trial and key in (ord("o"),ord("p")):
                    controller.intent=replace(v,articulation=clamp(v.articulation+(.1 if key==ord("o") else -.1)))
                if not a.guided_trial and key==ord("g"):
                    controller.intent=replace(v,swing=.15 if v.swing==0 else 0.)
                if not a.guided_trial and key in (ord('d'),ord('f')):
                    controller.intent=replace(v,density=clamp(v.density+(.1 if key==ord('d') else -.1)))
                if not a.guided_trial and key in (ord('b'),ord('n')):
                    controller.intent=replace(v,flow=clamp(v.flow+(.1 if key==ord('b') else -.1)))
                if not a.guided_trial and key in (ord("+"),ord("="),ord("-")) and (controller.state=="STANDBY" or controller.tempo_dynamic):
                    controller.intent=replace(v,bpm=round(clamp(v.bpm+(4 if key!=ord("-") else -4),43.,210.)))
                    controller.tempo_assist.reset()
                    conductor.reset()
    finally:
        if pose is not None: pose.close()
        if cap is not None: cap.release()
        cv2.destroyAllWindows()
        worker.shutdown(wait=False,cancel_futures=True)
        a.log.parent.mkdir(parents=True,exist_ok=True)
        a.log.write_text(json.dumps(log,indent=2),encoding="utf-8")
        if recorder is not None:
            print('Recorded notes:',recorder.save(a.record,{'seed':performance_seed,'programs':list(audio_programs),'quality':a.quality}))


if __name__=="__main__":
    main()
