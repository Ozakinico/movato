"""Small shared stereo room (early reflections + damped feedback).
No convolution, extra samples, or per-instrument effects. Default light disables it.
Ring buffers allocated once; minimum delay > max callback slice.
"""
class Room:
    def __init__(self,rate,block,wet):
        import numpy as np
        self.np=np
        self.wet=wet
        self.lines=[np.zeros((max(block+1,round(rate*t)),2),dtype=np.float32)
                    for t in (.037,.059,.083)]
        self.indices=[0]*len(self.lines)
        self.temp=np.empty((block,2),dtype=np.float32)

    def reset(self):
        for line in self.lines:
            line.fill(0)
        self.indices=[0]*len(self.lines)

    def process(self,out):
        if not self.wet or not len(out):
            return
        frames=len(out)
        wet=self.temp[:frames]
        wet.fill(0)
        # Three short, decorrelated delay taps. Feedback below unity.
        for k,line in enumerate(self.lines):
            pos=self.indices[k]
            done=0
            while done<frames:
                n=min(frames-done,len(line)-pos)
                old=line[pos:pos+n]
                dry=out[done:done+n]
                wet[done:done+n]+=old[:,::-1] if k%2 else old
                old*=.45
                old+=dry*.52
                done+=n
                pos=(pos+n)%len(line)
            self.indices[k]=pos
        out*=1-self.wet*.25
        out+=wet*(self.wet/3)
