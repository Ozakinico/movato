"""SoundFont playback on the PortAudio callback. Pure event scheduler is separately testable.
Python allocations and GIL are acceptable only in this prototype, not production RT audio.
"""
import heapq
import itertools
import queue
import time


class Scheduler:
    def __init__(self,rate,programs,recorder=None,*,touch_programs=(),stroke_sync=False,preserve_grid=False):
        self.rate=rate
        self.recorder=recorder
        self.programs=tuple(dict.fromkeys(programs))
        if len(self.programs)>15 or any(not 0<=p<128 for p in self.programs):
            raise ValueError("choose <=15 pitched GM programs")
        channels=[i for i in range(16) if i!=9]
        self.channels=dict(zip(self.programs,channels))
        self.channels[128]=9
        self.program_for_channel={c:p for p,c in self.channels.items()}
        self.last_block_end=None
        self.commands=queue.SimpleQueue()
        self.events=[]
        self.held=[]
        self.hold_anchor=None
        self.ids=itertools.count()
        self.active={}
        self.direct_ids=set()
        self.user_ids=set()
        self.epoch=0
        self.late=0
        from performer_touch import TouchEngine
        self.touch=TouchEngine(tuple(p for p in touch_programs if p in self.programs)) if touch_programs else None
        self.touch_feedback=None
        self.metronome_enabled=False
        self.click_offsets=[]
        self.stroke_sync=stroke_sync
        self.preserve_grid=preserve_grid
        self.synced_attacks=0
        self.sync_advance_ms=[]
        self.predicted_stroke=None
        self.predicted_attacks=0
        self.last_sync=-1e9

    def trace(self,t,kind,ch,pitch,velocity=0,direct=False):
        if self.recorder is not None:
            self.recorder.event(t,kind,self.program_for_channel[ch],pitch,velocity,direct)

    def reset(self):
        self.epoch+=1
        self.commands.put(("reset",self.epoch))

    def retime(self,anchor,ratio,phase_shift=0.,horizon=1.):
        self.commands.put(('retime',self.epoch,anchor,ratio,phase_shift,horizon))

    def hold(self,at):
        self.commands.put(('hold',self.epoch,at))

    def unhold(self,delay):
        self.commands.put(('unhold',self.epoch,delay))

    def transition(self,at):
        self.commands.put(('transition',self.epoch,at))

    def release(self):
        self.epoch+=1
        self.commands.put(("release",self.epoch))

    def note(self,at,duration,pitch,program,velocity,style=None,user=False):
        if program not in self.channels or duration<=0:
            return
        self.commands.put(("note",self.epoch,at,duration,self.channels[program],pitch,velocity,next(self.ids),style,user))

    def expression(self,program,number,value):
        if program in self.channels and program!=128:
            self.commands.put(("cc",self.epoch,self.channels[program],number,value))

    def performer_control(self,observed,state,strength=None,prediction=None):
        if self.touch is not None:
            self.commands.put(('touch',self.epoch,observed,state,strength,prediction))

    def _reset_pulse(self):
        self.predicted_stroke=None
        self.last_sync=-1e9

    def _sync_attack(self,start,observed):
        # Only advance the nearest not-yet-dispatched generated lead onset.
        # Never retrigger a sounding pitch or pull a distant note forward.
        if not self.stroke_sync or self.preserve_grid or not self.touch.programs or self.hold_anchor is not None:return
        if not 0<=start-observed<=.16 or start-self.last_sync<.18:return
        ch=self.channels[self.touch.programs[0]]
        candidates=[e for e in self.events if e[1]==1 and e[3]==ch and e[2] not in self.user_ids and (ch,e[4]) not in self.active and .008<=e[0]-start<=.070]
        if not candidates:return
        at=min(e[0] for e in candidates)
        group=[e for e in candidates if abs(e[0]-at)<=.004]
        # Do not overtake a prior attack or create a same-pitch overlap.
        ids={e[2] for e in group}
        if any(e[1]==1 and e[3]==ch and e[2] not in ids and start<=e[0]<=at+.004 for e in self.events):return
        self.events=[(start,*e[1:]) if e[1]==1 and e[2] in ids else e for e in self.events]
        heapq.heapify(self.events)
        self.last_sync=start
        self.synced_attacks+=len(ids)
        self.sync_advance_ms.extend([1000*(at-start)]*len(ids))
        self.sync_advance_ms=self.sync_advance_ms[-2048:]

    def pulse_diagnostics(self):
        return dict(synced_attacks=self.synced_attacks,predicted_accent_attacks=self.predicted_attacks,
                    max_attack_advance_ms=max(self.sync_advance_ms,default=0.))

    def metronome(self,enabled):
        self.commands.put(('metronome',bool(enabled)))

    def beat(self,at,accent=False):
        self.commands.put(('beat',self.epoch,at,bool(accent),next(self.ids)))

    def block(self,start,frames,synth,write):
        # start and event times share PortAudio stream/DAC clock.
        self.click_offsets=[]
        while True:
            try:
                cmd=self.commands.get_nowait()
            except queue.Empty:
                break
            if cmd[0]=="reset":
                for ch,pitch in self.active: self.trace(start,'off',ch,pitch)
                self.events.clear()
                self.held.clear()
                self.hold_anchor=None
                self._reset_pulse()
                self.synced_attacks=0;self.predicted_attacks=0;self.sync_advance_ms=[]
                self.active.clear()
                self.direct_ids.clear()
                self.user_ids.clear()
                if self.touch is not None:self.touch.reset()
                for ch in self.channels.values():
                    synth.all_sounds_off(ch)
                if hasattr(synth,"reset_room"):
                    synth.reset_room()
                if hasattr(synth,"cc"):
                    for ch in self.channels.values():
                        if ch!=9:
                            synth.cc(ch,1,0)
                            synth.cc(ch,11,100)
            elif cmd[0]=="hold":
                _,epoch,anchor=cmd
                if epoch==self.epoch and self.hold_anchor is None:
                    self.hold_anchor=max(start,anchor)
                    self._reset_pulse()
                    self.held=[e for e in self.events if e[0]>self.hold_anchor and e[2] not in self.direct_ids]
                    self.events=[e for e in self.events if not (e[0]>self.hold_anchor and e[2] not in self.direct_ids)]
                    heapq.heapify(self.events)
            elif cmd[0]=="unhold":
                _,epoch,delay=cmd
                if epoch==self.epoch and self.hold_anchor is not None:
                    # No catch-up burst after a long hold. Preserve relative times.
                    shift=max(delay,start-self.hold_anchor,0.)
                    self.events.extend((e[0]+shift,*e[1:]) for e in self.held)
                    heapq.heapify(self.events)
                    self.held.clear()
                    self.hold_anchor=None
            elif cmd[0]=="retime":
                _,epoch,anchor,ratio,phase_shift,horizon=cmd
                if epoch==self.epoch and self.hold_anchor is None:
                    anchor=max(anchor,start)
                    self.events=[(anchor+(e[0]-anchor)*ratio+phase_shift*min(1.,(e[0]-anchor)/horizon),*e[1:])
                        if e[0]>anchor and e[1]!=-1 and e[2] not in self.direct_ids else e
                        for e in self.events]
                    heapq.heapify(self.events)
            elif cmd[0]=="transition":
                _,epoch,at=cmd
                if epoch==self.epoch:
                    at=max(start,at)
                    self._reset_pulse()
                    self.held.clear()
                    self.hold_anchor=None
                    self.events=[e for e in self.events if e[0]<at]
                    heapq.heapify(self.events)
                    self.direct_ids.intersection_update(e[2] for e in self.events)
                    self.user_ids.intersection_update(e[2] for e in self.events)
                    heapq.heappush(self.events,(at,-1,next(self.ids),-1,-1,0,None))
            elif cmd[0]=="release":
                self._reset_pulse()
                self.events.clear()
                self.held.clear()
                self.hold_anchor=None
                for ch,pitch in self.active:
                    synth.noteoff(ch,pitch)
                    self.trace(start,'off',ch,pitch)
                self.active.clear()
                self.direct_ids.clear()
                self.user_ids.clear()
                if self.touch is not None:self.touch.reset()
            elif cmd[0]=='metronome':
                self.metronome_enabled=cmd[1]
            elif cmd[0]=='beat':
                _,epoch,at,accent,ident=cmd
                if epoch==self.epoch and at>=start:
                    e=(at,2,ident,-1,int(accent),0,None)
                    if self.hold_anchor is not None and at>self.hold_anchor:self.held.append(e)
                    else:heapq.heappush(self.events,e)
            elif cmd[0]=='touch':
                _,epoch,observed,state,strength,prediction=cmd
                if epoch==self.epoch and self.touch is not None:
                    self.touch.update(observed,state)
                    self.predicted_stroke=prediction if self.stroke_sync and state is not None and prediction is not None and prediction>=start-.055 else None
                    if strength is not None:
                        self.touch.stroke(observed,strength)
                        if state is not None:self._sync_attack(start,observed)
            elif cmd[0]=="cc":
                _,epoch,ch,number,value=cmd
                if epoch==self.epoch:
                    synth.cc(ch,number,value)
                    self.trace(start,'cc',ch,number,value)
            else:
                _,epoch,at,duration,ch,pitch,vel,ident,style,user=cmd
                if epoch!=self.epoch:
                    continue
                # None denotes a direct hit at the next available output block.
                direct=at is None
                if direct:
                    at=start
                end=at+duration
                if end<=start:
                    self.late+=1
                    continue
                if at<start:
                    self.late+=1
                    at=start
                if direct: self.direct_ids.add(ident)
                if user or direct: self.user_ids.add(ident)
                if ch==9 and not direct:
                    # Coalesce scheduled automatic/manual hits of the same instrument
                    # on the same grid position. A manual hit takes precedence.
                    matches=[e for e in self.events+self.held if e[1]==1 and e[3]==ch and e[4]==pitch and abs(e[0]-at)<=.018]
                    if matches:
                        if not user and any(e[2] in self.user_ids for e in matches):
                            self.user_ids.discard(ident)
                            continue
                        ids={e[2] for e in matches}
                        self.events=[e for e in self.events if e[2] not in ids]
                        self.held=[e for e in self.held if e[2] not in ids]
                        self.user_ids.difference_update(ids)
                        heapq.heapify(self.events)
                for event in ((at,1,ident,ch,pitch,vel,style),(end,0,ident,ch,pitch,0,None)):
                    if not direct and self.hold_anchor is not None and event[0]>self.hold_anchor:
                        self.held.append(event)
                    else:
                        heapq.heappush(self.events,event)
        if self.touch is not None and self.touch.updates:
            for program,value in self.touch.step(start,frames/self.rate).items():
                ch=self.channels[program]
                synth.cc(ch,11,value)
                self.trace(start,'cc',ch,11,value)
        pos=0
        end=start+frames/self.rate
        while self.events and self.events[0][0]<end:
            at,on,ident,ch,pitch,vel,style=heapq.heappop(self.events)
            if on==2:
                if self.metronome_enabled and at>=start:
                    self.click_offsets.append((min(frames-1,max(0,round((at-start)*self.rate))),bool(pitch)))
                continue
            offset=max(pos,min(frames,round((at-start)*self.rate)))
            if offset>pos:
                write(pos,offset,synth.get_samples(offset-pos))
                pos=offset
            actual=start+offset/self.rate
            if on==-1:
                for active_ch,active_pitch in self.active:
                    synth.noteoff(active_ch,active_pitch)
                    self.trace(actual,'off',active_ch,active_pitch)
                self.active.clear()
                continue
            key=(ch,pitch)
            if on:
                # Transform only generated pitched notes at their actual attack.
                # Reuse their existing off event so reset/hold/retime stay coherent.
                if self.touch is not None and ch!=9 and ident not in self.user_ids:
                    off_index=next((i for i,e in enumerate(self.events) if e[1]==0 and e[2]==ident),None)
                    if off_index is not None:
                        off=self.events[off_index]
                        duration=max(0.,off[0]-actual)
                        if duration>0:
                            vel,length=self.touch.attack(self.program_for_channel[ch],vel,duration,actual)
                            if self.predicted_stroke is not None and self.touch.programs and self.touch.target is not None and self.touch.observed is not None and actual-self.touch.observed<=.35 and self.program_for_channel[ch]==self.touch.programs[0] and abs(actual-self.predicted_stroke)<=.055:
                                vel=min(127,round(vel*1.12));self.predicted_attacks+=1
                            if length<duration-1e-6:
                                self.events[off_index]=(actual+length,*off[1:])
                                heapq.heapify(self.events)
                if key in self.active:
                    synth.noteoff(ch,pitch)
                    self.trace(actual,'off',ch,pitch)
                if style is not None:
                    synth.articulate(ch,style,not any(other[0]==ch and other!=key for other in self.active))
                self.active[key]=ident
                synth.noteon(ch,pitch,vel)
                self.trace(actual,'on',ch,pitch,vel,ident in self.user_ids)
            else:
                self.direct_ids.discard(ident)
                self.user_ids.discard(ident)
                if self.active.get(key)==ident:
                    synth.noteoff(ch,pitch)
                    self.trace(actual,'off',ch,pitch)
                    self.active.pop(key,None)
        if pos<frames:
            write(pos,frames,synth.get_samples(frames-pos))
        if self.touch is not None:
            # Publish one immutable snapshot from the audio thread. It describes
            # dispatched MIDI state, not measured acoustic volume or release tails.
            active=sum(self.program_for_channel[ch] in self.touch.programs and ident not in self.user_ids for (ch,_),ident in self.active.items())
            lead=self.touch.cc.get(self.touch.programs[0]) if self.touch.programs else None
            self.touch_feedback=(active,lead,round(self.touch.accent,2))
        self.last_block_end=end


class ClickMixer:
    """Monitor-only click; independent of SoundFont, MIDI recorder and AI history."""
    def __init__(self,rate):
        import numpy as np
        t=np.arange(max(1,round(rate*.026)))/rate
        envelope=np.minimum(1.,t/.001)*np.exp(-t/.0055)
        self.waveforms=tuple((gain*np.sin(2*np.pi*hz*t)*envelope).astype(np.float32) for hz,gain in ((880,.035),(1320,.05)))
        self.tail=None

    def mix(self,out,clicks,enabled):
        import numpy as np
        if not enabled:
            self.tail=None;return
        if self.tail is None and not clicks:return
        if self.tail is not None:
            n=min(len(out),len(self.tail));out[:n]+=self.tail[:n,None]
            self.tail=self.tail[n:] if n<len(self.tail) else None
        for offset,accent in clicks:
            wave=self.waveforms[int(accent)]
            n=min(len(out)-offset,len(wave))
            if n<=0:continue
            out[offset:offset+n]+=wave[:n,None]
            if n<len(wave):self.tail=wave[n:]
        np.clip(out,-1.,1.,out=out)


class LiveAudio:
    def __init__(self,soundfont,programs,rate=48000,block=256,*,quality="light",patches=None,sfizz_lib=None,max_sfz=3,recorder=None,preload_sf2=False,role_seating=False,touch_programs=(),stroke_sync=False,preserve_grid=False):
        import sounddevice as sd
        from audio_bank import Bank
        self.rate=rate
        self.block_size=block
        self.scheduler=Scheduler(rate,programs,recorder,touch_programs=touch_programs,stroke_sync=stroke_sync,preserve_grid=preserve_grid)
        self.click_mixer=ClickMixer(rate)
        self.synth=Bank(soundfont,self.scheduler.channels,rate,block,quality,patches,sfizz_lib,max_sfz,preload_sf2=preload_sf2,role_seating=role_seating)
        self.flags=0
        self.callback_load=0.
        self.callback_peak=0.
        self.callback_count=0
        self.callback_overruns=0
        self.callback_worst=None
        try:
            self.stream=sd.OutputStream(samplerate=rate,channels=2,dtype="float32",
                blocksize=block,latency="low",callback=self.callback)
        except BaseException:
            self.synth.delete()
            raise

    def callback(self,outdata,frames,timing,status):
        begin=time.perf_counter()
        if status:
            self.flags+=1
        def write(a,b,samples):
            outdata[a:b]=samples
        self.scheduler.block(timing.outputBufferDacTime,frames,self.synth,write)
        self.click_mixer.mix(outdata,self.scheduler.click_offsets,self.scheduler.metronome_enabled)
        load=(time.perf_counter()-begin)*self.rate/max(1,frames)
        self.callback_load=.95*self.callback_load+.05*load
        self.callback_count+=1
        if load>=1.:self.callback_overruns+=1
        if load>self.callback_peak:
            self.callback_peak=load
            self.callback_worst=dict(time=time.monotonic(),frames=frames,seconds=load*frames/self.rate,load=load)

    def callback_diagnostics(self):
        return dict(callback_count=self.callback_count,callback_overruns=self.callback_overruns,callback_worst=self.callback_worst,
                    performer_touch=self.scheduler.touch.diagnostics() if getattr(self.scheduler,'touch',None) is not None else None,
                    performer_pulse=self.scheduler.pulse_diagnostics() if hasattr(self.scheduler,'pulse_diagnostics') else None)

    def schedule_lead(self):
        # Reserve time for already queued output buffers. A scheduled drum must
        # never deliberately target a beat that has already reached the DAC queue.
        end=self.scheduler.last_block_end
        queued=0. if end is None else max(0.,end-self.stream.time)
        return max(.035,float(self.stream.latency)+2*self.block_size/self.rate,queued+.010)

    def schedule(self,at,note,style=None):
        target=self.stream.time+(at-time.monotonic())
        self.scheduler.note(target,note.duration,note.pitch,note.program,note.velocity,style,user=note.locked)

    def metronome(self,enabled):
        self.scheduler.metronome(enabled)

    def schedule_beat(self,at,accent=False):
        target=self.stream.time+(at-time.monotonic())
        self.scheduler.beat(target,accent)

    def expression(self,values,exclude=()):
        for program in self.scheduler.programs:
            if program in exclude:
                continue
            for number,value in zip((1,11),values):
                self.scheduler.expression(program,number,value)

    def performer_control(self,observed,state,strength=None,prediction=None):
        offset=self.stream.time-time.monotonic()
        self.scheduler.performer_control(observed+offset,state,strength,prediction+offset if prediction is not None else None)

    def direct(self,pitch,program,velocity,duration):
        self.scheduler.note(None,duration,pitch,program,velocity)

    def drum(self,pitch,velocity):
        # Schedule immediately; the callback starts it on the next available block.
        self.scheduler.note(None,.12,pitch,128,velocity)

    def reset(self):
        self.scheduler.reset()

    def retime(self,warp):
        anchor=self.stream.time+(warp.anchor-time.monotonic())
        self.scheduler.retime(anchor,warp.ratio,warp.phase_shift,warp.horizon)

    def hold(self,at):
        target=self.stream.time+(at-time.monotonic())
        self.scheduler.hold(target)

    def unhold(self,delay):
        self.scheduler.unhold(delay)

    def transition(self,at):
        target=self.stream.time+(at-time.monotonic())
        self.scheduler.transition(target)

    def release(self):
        self.scheduler.release()

    def __enter__(self):
        self.stream.start()
        return self

    def __exit__(self,*_):
        self.stream.abort()
        self.stream.close()
        if self.scheduler.recorder is not None and self.scheduler.last_block_end is not None:
            self.scheduler.recorder.event(self.scheduler.last_block_end,'end',0,0)
        self.synth.delete()
