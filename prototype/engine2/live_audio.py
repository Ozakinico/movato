"""SoundFont playback on the PortAudio callback. Pure event scheduler is separately testable.
Python allocations and GIL are acceptable only in this prototype, not production RT audio.
"""
import heapq
import itertools
import queue
import time


class Scheduler:
    def __init__(self,rate,programs):
        self.rate=rate
        self.programs=tuple(dict.fromkeys(programs))
        if len(self.programs)>15 or any(not 0<=p<128 for p in self.programs):
            raise ValueError("choose <=15 pitched GM programs")
        channels=[i for i in range(16) if i!=9]
        self.channels=dict(zip(self.programs,channels))
        self.channels[128]=9
        self.commands=queue.SimpleQueue()
        self.events=[]
        self.ids=itertools.count()
        self.active={}
        self.epoch=0
        self.late=0

    def reset(self):
        self.epoch+=1
        self.commands.put(("reset",self.epoch))

    def note(self,at,duration,pitch,program,velocity):
        if program not in self.channels or duration<=0:
            return
        self.commands.put(("note",self.epoch,at,duration,self.channels[program],pitch,velocity,next(self.ids)))

    def block(self,start,frames,synth,write):
        # start and event times share PortAudio stream/DAC clock.
        while True:
            try:
                cmd=self.commands.get_nowait()
            except queue.Empty:
                break
            if cmd[0]=="reset":
                self.events.clear()
                self.active.clear()
                for ch in self.channels.values():
                    synth.all_sounds_off(ch)
            else:
                _,epoch,at,duration,ch,pitch,vel,ident=cmd
                if epoch!=self.epoch:
                    continue
                # None denotes a direct hit at the next available output block.
                if at is None:
                    at=start
                end=at+duration
                if end<=start:
                    self.late+=1
                    continue
                if at<start:
                    self.late+=1
                    at=start
                heapq.heappush(self.events,(at,1,ident,ch,pitch,vel))
                heapq.heappush(self.events,(end,0,ident,ch,pitch,0))
        pos=0
        end=start+frames/self.rate
        while self.events and self.events[0][0]<end:
            at,on,ident,ch,pitch,vel=heapq.heappop(self.events)
            offset=max(pos,min(frames,round((at-start)*self.rate)))
            if offset>pos:
                write(pos,offset,synth.get_samples(offset-pos))
                pos=offset
            key=(ch,pitch)
            if on:
                if key in self.active:
                    synth.noteoff(ch,pitch)
                self.active[key]=ident
                synth.noteon(ch,pitch,vel)
            elif self.active.get(key)==ident:
                synth.noteoff(ch,pitch)
                self.active.pop(key,None)
        if pos<frames:
            write(pos,frames,synth.get_samples(frames-pos))


class LiveAudio:
    def __init__(self,soundfont,programs,rate=48000,block=256):
        import numpy as np
        import sounddevice as sd
        import fluidsynth
        self.np=np
        self.rate=rate
        self.scheduler=Scheduler(rate,programs)
        self.synth=fluidsynth.Synth(gain=.32,samplerate=float(rate),channels=16)
        try:
            sfid=self.synth.sfload(str(soundfont))
            if sfid<0:
                raise RuntimeError("SoundFont could not be loaded")
            for program,ch in self.scheduler.channels.items():
                bank,preset=(128,0) if program==128 else (0,program)
                if self.synth.program_select(ch,sfid,bank,preset)!=0:
                    raise RuntimeError(f"SoundFont is missing GM program {program}")
            self.flags=0
            self.stream=sd.OutputStream(samplerate=rate,channels=2,dtype="float32",
                blocksize=block,latency="low",callback=self.callback)
        except BaseException:
            self.synth.delete()
            raise

    def callback(self,outdata,frames,timing,status):
        if status:
            self.flags+=1
        def write(a,b,samples):
            outdata[a:b]=self.np.asarray(samples,dtype=self.np.float32).reshape(-1,2)/32768.
        self.scheduler.block(timing.outputBufferDacTime,frames,self.synth,write)

    def schedule(self,at,note):
        target=self.stream.time+(at-time.monotonic())
        self.scheduler.note(target,note.duration,note.pitch,note.program,note.velocity)

    def drum(self,pitch,velocity):
        # Schedule immediately; the callback starts it on the next available block.
        self.scheduler.note(None,.12,pitch,128,velocity)

    def reset(self):
        self.scheduler.reset()

    def __enter__(self):
        self.stream.start()
        return self

    def __exit__(self,*_):
        self.stream.abort()
        self.stream.close()
        self.synth.delete()
