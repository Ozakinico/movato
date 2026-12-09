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

# Preserve and reuse ONLY the motion probe and fallback from movato, not melo.
PHASE1=Path(__file__).resolve().parent.parent/"phase1"
sys.path.append(str(PHASE1))
from core import Strike
from music import Engine, Expression


class Fallback:
    def __init__(self,seed,programs):
        self.engine=Engine(seed)
        self.programs=programs

    def __call__(self,intent,bars):
        result=[]
        scale=60/intent.bpm
        roles=dict(zip(("melody","bass","harmony"),self.programs))
        for i in range(bars):
            bar=self.engine.generate(Expression(intent.energy,intent.register,intent.swing))
            for n in bar.notes:
                if n.role not in roles:
                    continue
                result.append(Event((i*4+n.beat+n.offset)*scale,n.duration*scale,
                    n.pitch,roles[n.role],max(1,min(127,round(n.velocity*94)))))
        return result


def generate(model,req,seed,programs):
    from arrangement import arrange
    from performance import shape_performance
    raw=model.generate(req.seconds,seed,profile=req.intent.profile,bpm=req.intent.bpm,
        programs=programs,locked=req.theme,tonal=req.tonal,history=req.history,history_seconds=req.history_seconds,
        register=req.intent.register,articulation=req.intent.articulation,
        tension=req.intent.tension,max_events=160)
    return shape_performance(weave_theme(raw,req.theme,req.intent.profile,len(programs)) if req.theme else arrange(raw,(),req.intent.profile,max_programs=len(programs)),
        req.intent.bpm,req.intent.profile,req.intent.swing)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--soundfont",type=Path)
    p.add_argument("--bank",type=Path,help="optional SFZ patch manifest")
    p.add_argument("--sfizz-lib",type=Path,help="native sfizz 1.2.3 shared library")
    p.add_argument("--quality",choices=("light","balanced","cinematic"),default="light")
    p.add_argument("--max-sfz",type=int,choices=range(1,9),default=3)
    p.add_argument("--device",choices=("cpu","mps"),default="cpu")
    p.add_argument("--offline",action="store_true")
    p.add_argument("--fallback-only",action="store_true")
    p.add_argument("--keyboard",action="store_true")
    p.add_argument("--camera",type=int,default=0)
    p.add_argument("--motion",choices=("lite","full","heavy"),default="full")
    p.add_argument("--no-hands",action="store_true")
    p.add_argument("--camera-height",type=int,choices=(480,720,1080),default=720)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--bpm",type=float,default=108.)
    p.add_argument("--bars",type=int,choices=(1,2,4),default=1)
    p.add_argument("--ensemble",choices=tuple(PRESETS),default="compact")
    p.add_argument("--programs",nargs="+",type=int,help="3–8 distinct GM programs, lead/bass/comp first")
    p.add_argument("--direct-program",type=int,help="optional separate direct melody program (M toggles mode)")
    p.add_argument("--block",type=int,default=256)
    p.add_argument("--rate",type=int,default=48000)
    p.add_argument("--log",type=Path,default=Path("auditions/live.json"))
    a=p.parse_args()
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
    controller=Controller(a.bpm)
    planner=Planner(a.bars)
    director=Director(a.programs)
    ending=EndingGesture()
    end_started=None
    tail_until=None
    rearm_block=False
    motion_ms=(0.,0.)
    hand_count=0
    fallback=Fallback(a.seed,a.programs)
    worker=ThreadPoolExecutor(max_workers=1)
    model=None
    loading=None
    future=None
    pending_req=None
    if not a.fallback_only:
        from models import Anticipatory
        loading=worker.submit(Anticipatory,a.device,None,a.offline)
    log=[]
    cap=pose=None
    right,left=Strike(),Strike()
    hold_until=-1.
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
            cap=cv2.VideoCapture(a.camera)
            if not cap.isOpened():
                raise RuntimeError("Cannot open camera; check camera permission")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,{480:640,720:1280,1080:1920}[a.camera_height])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,a.camera_height)
            pose=MotionTracker(mp,a.motion,not a.no_hands)
        with LiveAudio(a.soundfont,audio_programs,a.rate,a.block,quality=a.quality,patches=patches,sfizz_lib=a.sfizz_lib,max_sfz=a.max_sfz) as audio:
            log.append({"audio_quality":a.quality,"sfz_programs":[p for p in (*audio_programs,128) if p in patches]})
            def prepare_end(now):
                nonlocal end_started
                if controller.state!="PERFORMING" or end_started is not None:
                    return
                end_started=now
                # Commit only through the next beat; release old notes at that beat.
                # The user's final gesture can cancel the transition even before it occurs.
                current=planner.current
                beat=60/(current.intent.bpm if current else controller.intent.bpm)
                origin=current.origin if current else now
                landing=origin+max(0,math.ceil((now+.025-origin)/beat))*beat
                audio.transition(landing)
                close=director.close_notes(controller.intent,until=landing-origin if current else None)
                planner.reset()
                controller.state="ENDING"
                director.state="ending"
                for item in plan_playing(close,controller.intent,patches):
                    audio.schedule(landing,item.note,item.style)
                log.append({"ending":"prepare","time":now,"landing":landing})
            def finish_end(now):
                nonlocal end_started,tail_until,rearm_block
                if controller.state not in ("ENDING","PERFORMING"):
                    return
                audio.release()
                planner.reset()
                end_started=None
                tail_until=now+1.5
                rearm_block=True
                controller.state="RELEASING"
                ending.reset()
                log.append({"ending":"cutoff","time":now})
            def cancel_end(now):
                nonlocal end_started
                if controller.state!="ENDING":
                    return
                audio.release()
                planner.begin(now+.10)
                controller.state="PERFORMING"
                director.state="develop"
                end_started=None
                ending.reset()
                log.append({"ending":"cancel","time":now})
            while True:
                hits=[]
                gesture=()
                ready=False
                now=time.monotonic()
                if a.keyboard:
                    image=np.zeros((480,640,3),dtype=np.uint8)
                    if controller.state not in ("ENDING","RELEASING"):
                        controller.update(now,True)
                else:
                    ok,image=cap.read()
                    now=time.monotonic()
                    if not ok:
                        break
                    lm_result,hand_result,hands,pose_ms,hand_ms=pose.process(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),now)
                    motion_ms=(pose_ms,hand_ms)
                    hand_count=len(hands)
                    lm=lm_result.pose_landmarks.landmark if lm_result.pose_landmarks else None
                    tracked=bool(lm and all(lm[i].visibility>=.65 for i in (11,12,15,16)))
                    ready=gate=False
                    spread,height=controller.intent.energy,controller.intent.register
                    if tracked:
                        scale=max(.08,abs(lm[11].x-lm[12].x))
                        sy=(lm[11].y+lm[12].y)/2
                        sx=(lm[11].x+lm[12].x)/2
                        # Mirror camera horizontal axis; chromatic pitch, explicit trigger.
                        finger_x=hands["right"].index[0]/(image.shape[1]/image.shape[0]) if "right" in hands else lm[16].x
                        melody_position=clamp(.5+(sx-finger_x)/(3*scale))
                        ready=lm[15].y<sy-.05*scale and lm[16].y<sy-.05*scale
                        gate=lm[15].y<sy-.2*scale and abs(lm[15].x-lm[11].x)>.55*scale
                        for hand,detector,i in (("right",right,16),("left",left,15)):
                            strength=detector.update(now,(lm[i].y-sy)/scale)
                            if strength is not None:
                                hits.append((hand,strength))
                        if hits:
                            hold_until=now+.23
                        if now>=hold_until:
                            spread=clamp((abs(lm[15].x-lm[16].x)/scale-.8)/2.5)
                            height=clamp(.5+(sy-(lm[15].y+lm[16].y)/2)/scale*.45)
                        if controller.state in ("PERFORMING","ENDING"):
                            both=len(hands)==2
                            gesture=ending.update(now,both,abs(lm[15].x-lm[16].x)/scale,
                                hands["left"].openness if both else 0.,hands["right"].openness if both else 0.,
                                level=all(abs(lm[i].y-sy)<1.1*scale for i in (15,16)))
                        if controller.state=="PERFORMING" and gate and "right" in hands and not hits:
                            v=controller.intent
                            controller.intent=replace(v,articulation=.9*v.articulation+.1*(1-hands["right"].openness))
                        pose.draw(image,lm_result,hand_result)
                    else:
                        right.update(now,0,False)
                        left.update(now,0,False)
                    if not tracked and controller.state in ("PERFORMING","ENDING"):
                        gesture=ending.update(now,False,0.,0.,0.)
                    if rearm_block and tracked and not ready:
                        rearm_block=False
                    if controller.state not in ("ENDING","RELEASING"):
                        controller.update(now,tracked,ready and not rearm_block,spread,height,gate)
                    image=cv2.flip(image,1)
                if "prepare" in gesture:
                    prepare_end(now)
                if "cutoff" in gesture:
                    finish_end(now)
                if "cancel" in gesture or (end_started is not None and now-end_started>3.5):
                    cancel_end(now)
                if tail_until is not None and now>=tail_until:
                    audio.reset()
                    controller.reset()
                    director.reset()
                    expression.reset()
                    tail_until=None
                if loading is not None and loading.done():
                    try:
                        model=loading.result()
                        model_status="model ready"
                    except Exception as exc:
                        model_status="MODEL LOAD FAILED"
                        log.append({"error":repr(exc)})
                        print(model_status,exc)
                    loading=None
                if future is not None and future.done():
                    try:
                        notes=future.result()
                        accepted=planner.complete(pending_req,notes)
                        model_status="model ready" if accepted else "model result discarded"
                    except Exception as exc:
                        planner.fail(pending_req)
                        retry_at=time.monotonic()+2.
                        model_status="MODEL GENERATION FAILED"
                        log.append({"error":repr(exc)})
                        print(model_status,exc)
                    future=None
                    pending_req=None
                def hit(hand,strength):
                    if controller.state in ("ENDING","RELEASING"):
                        return
                    result=controller.hit(now,hand)
                    if result in ("kick","snare"):
                        pitch=36 if result=="kick" else 38
                        vel=round(35+80*strength)
                        audio.drum(pitch,vel)
                        planner.direct_hit(now,pitch,vel)
                        log.append({"direct":result,"time":now,"velocity":vel})
                    elif result=="melody" and a.direct_program is not None:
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
                if not gesture and controller.state not in ("ENDING","RELEASING"):
                    for hand,strength in hits:
                        hit(hand,strength)
                # Schedule the first phrase as soon as cue becomes committed, but never
                # before its deadline. Tracking loss before the cue cancels the queue.
                if controller.state in ("SCHEDULED","PERFORMING"):
                    if planner.boundary is None:
                        planner.begin(controller.deadline)
                        fallback=Fallback(a.seed,a.programs)
                    if planner.due(now):
                        phrase=planner.take(now,controller.intent,fallback)
                        theme=director.recall(phrase.intent,phrase.seconds) if phrase.source=="fallback" else ()
                        notes=weave_theme(phrase.notes,theme,phrase.intent.profile,len(a.programs)) if theme else phrase.notes
                        played=plan_playing(notes,phrase.intent,patches)
                        if theme or (phrase.request and phrase.request.theme):
                            director.returned()
                        director.observe(tuple(x.note for x in played),phrase.intent,a.bars)
                        for item in played:
                            n=item.note
                            audio.schedule(phrase.origin+n.start,n,item.style)
                        # Future context uses the actual scheduled notes after range fitting.
                        planner.current=replace(phrase,notes=tuple(x.note for x in played))
                        log.append({"phrase":phrase.source,"origin":phrase.origin,
                            "seconds":phrase.seconds,"intent":vars(phrase.intent),"notes":len(played),
                            "articulations":dict(Counter(x.style for x in played)), "form":director.state,"tonal":director.tonal(),"theme_return":bool(theme or (phrase.request and phrase.request.theme))})
                    if model is not None and future is None and time.monotonic()>=retry_at:
                        req=planner.request(controller.intent)
                        if req is not None:
                            req=replace(req,theme=director.recall(req.intent,req.seconds),tonal=director.tonal())
                            planner.pending=req
                            pending_req=req
                            future=worker.submit(generate,model,req,(a.seed+req.sequence)%2**32,tuple(a.programs))
                            model_status="generating"
                    controller.tick(time.monotonic())
                    if controller.state=="PERFORMING":
                        values=expression.update(now,controller.intent)
                        if values is not None:
                            audio.expression(values,exclude=(a.direct_program,))
                elif planner.boundary is not None and controller.state not in ("ENDING","RELEASING"):
                    planner.reset()
                    audio.reset()
                    expression.reset()
                v=controller.intent
                lines=[f"movato / live engine2  {controller.state}  {len(controller.taps)}/4",
                    f"BPM {v.bpm:.1f} | {v.profile} | energy {v.energy:.2f} | register {v.register:.2f}",
                    f"Input {controller.mode} / {'conducting' if controller.conducting else 'drums'}",
                    f"Model {model_status} | AI {planner.model_phrases} | fallback {planner.fallback_phrases}",
                    f"Playing {planner.current.source if planner.current else '-'} | flags {audio.flags} | late {audio.scheduler.late}",
                    f"Audio {a.quality} | callback {100*audio.callback_load:.0f}% | peak {audio.synth.peak:.2f}",
                    f"Motion {a.motion} | hands {hand_count}/2 | pose {motion_ms[0]:.0f}ms hand {motion_ms[1]:.0f}ms",
                    f"Form {director.state} | bars {director.bars} | theme {director.theme is not None} | E prepare X release",
                    "A arm | SPACE kick/count | S snare/left cue | C roles | R reset | Q quit" if a.keyboard else
                    "Raise hands; 4 right taps OR left downbeat | C roles | R reset | Q quit"]
                cv2.rectangle(image,(0,0),(image.shape[1],230),(22,22,22),-1)
                for i,line in enumerate(lines):
                    cv2.putText(image,line,(8,20+25*i),cv2.FONT_HERSHEY_SIMPLEX,.45,(238,238,238),1,cv2.LINE_AA)
                cv2.imshow("movato / integrated live",image)
                key=cv2.waitKey(1)&255
                if key in (ord("q"),27):
                    log.append({"audio_flags":audio.flags,"callback_peak":audio.callback_peak,"audio_peak":audio.synth.peak,"clipped_blocks":audio.synth.clipped_blocks,"articulation_switches":audio.synth.switches,"deferred_switches":audio.synth.deferred_switches,"late_events":audio.scheduler.late})
                    break
                if key==ord("e"):
                    if controller.state=="ENDING": cancel_end(time.monotonic())
                    else: prepare_end(time.monotonic())
                if key==ord("x"):
                    finish_end(time.monotonic())
                if key==ord("r"):
                    controller.reset()
                    director.reset()
                    ending.reset()
                    end_started=tail_until=None
                    planner.reset()
                    audio.reset()
                    expression.reset()
                    right,left=Strike(),Strike()
                if key==ord("c"):
                    controller.set_mode({"auto":"conduct","conduct":"drums","drums":"auto","melody":"auto"}[controller.mode])
                if key==ord("m") and a.direct_program is not None:
                    controller.set_mode("auto" if controller.mode=="melody" else "melody")
                if a.keyboard and key in (ord("["),ord("]")):
                    melody_position=clamp(melody_position+(1 if key==ord("]") else -1)/max(1,melody_range[1]-melody_range[0]))
                if a.keyboard:
                    now=time.monotonic()
                    controller.tick(now)
                    if key==ord("a"):
                        rearm_block=False
                        controller.arm(now)
                    if key==32:
                        hit("right",.8)
                    if key==ord("s"):
                        hit("left",.8)
                    if key in (ord("1"),ord("2"),ord("3")):
                        controller.intent=replace(controller.intent,energy={ord("1"):.15,ord("2"):.5,ord("3"):.9}[key])
                # These independent debug controls are also available with a camera.
                v=controller.intent
                if key in (ord("h"),ord("j")):
                    controller.intent=replace(v,register=clamp(v.register+(.1 if key==ord("h") else -.1)))
                if key in (ord("u"),ord("i")):
                    controller.intent=replace(v,tension=clamp(v.tension+(.1 if key==ord("u") else -.1)))
                if key in (ord("o"),ord("p")):
                    controller.intent=replace(v,articulation=clamp(v.articulation+(.1 if key==ord("o") else -.1)))
                if key==ord("g"):
                    controller.intent=replace(v,swing=.15 if v.swing==0 else 0.)
                if key in (ord("+"),ord("="),ord("-")):
                    controller.intent=replace(v,bpm=clamp(v.bpm+(4 if key!=ord("-") else -4),43.,210.))
    finally:
        if pose is not None: pose.close()
        if cap is not None: cap.release()
        cv2.destroyAllWindows()
        worker.shutdown(wait=False,cancel_futures=True)
        a.log.parent.mkdir(parents=True,exist_ok=True)
        a.log.write_text(json.dumps(log,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
