"""Bar preparation on a worker; direct drums never wait for generation."""
from concurrent.futures import ThreadPoolExecutor
import time
from music import Engine, Expression
from music_audio import render_bar


class LiveMusic:
    def __init__(self,audio,seed):
        self.audio=audio
        self.seed=seed
        self.worker=ThreadPoolExecutor(max_workers=1)
        self.engine=None
        self.future=None
        self.origin=None
        self.next_index=0
        self.bpm=None
        self.missed=0

    def reset(self):
        if self.future is not None:
            self.future.cancel()
        self.future=None
        self.engine=None
        self.origin=None
        self.next_index=0
        self.bpm=None

    def begin(self,deadline,bpm):
        self.reset()
        self.engine=Engine(self.seed)
        self.origin=deadline
        self.bpm=bpm
        self.missed=0

    def update(self,expr):
        if self.engine is None:
            return
        if self.future is not None and self.future.done():
            index=self.next_index-1
            future,self.future=self.future,None
            try:
                bar,events=future.result()
            except Exception as exc:
                print("Generation failed:",exc)
                self.missed+=1
            else:
                start=self.origin+index*240/self.bpm
                for offset,sample in events:
                    self.audio.schedule(sample,start+offset)
                print(f"Bar {bar.index+1}: chord {bar.root+1}, notes {len(bar.notes)}")
        if self.future is None:
            start=self.origin+self.next_index*240/self.bpm
            if start < time.monotonic()-.15:
                # Do not dump a late bar into the current audio buffer.
                skipped=int((time.monotonic()-start)//(240/self.bpm))+1
                self.next_index+=skipped
                self.missed+=skipped
                start=self.origin+self.next_index*240/self.bpm
            if time.monotonic()>=start-.40:
                engine,bpm,rate=self.engine,self.bpm,self.audio.rate
                def prepare():
                    bar=engine.generate(expr)
                    return bar,render_bar(bar,bpm,rate)
                self.future=self.worker.submit(prepare)
                self.next_index+=1

    def close(self):
        self.reset()
        self.worker.shutdown(wait=True,cancel_futures=True)
