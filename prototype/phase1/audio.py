"""Phase 1 audio probe: original synthetic samples, not the production audio engine."""
from collections import deque
import time
import numpy as np
import sounddevice as sd


def samples(rate):
    def times(seconds):
        return np.arange(int(rate*seconds), dtype=np.float64)/rate
    def attack(t):
        return np.minimum(1, t/0.003)
    t = times(.45)
    kick = .45*np.sin(2*np.pi*(48*t + 8*(1-np.exp(-t*35))))*np.exp(-t*15)*attack(t)
    t = times(.25)
    noise = np.random.default_rng(7).uniform(-1, 1, len(t))
    snare = (.20*noise + .14*np.sin(2*np.pi*178*t))*np.exp(-t*23)*attack(t)
    t = times(.8)
    # A single diagnostic chord: NOT generated music or a musical default for the product.
    start = .10*sum(np.sin(2*np.pi*f*t) for f in (261.626, 329.628, 391.995))
    start *= np.minimum(1, t/.02)*np.exp(-t*5)
    return {k: np.asarray(v, dtype=np.float32) for k,v in
            [('kick',kick),('snare',snare),('start',start)]}


class Audio:
    def __init__(self, rate=48000, block=128):
        self.rate = rate
        self.bank = samples(rate)
        self.scheduled = deque(maxlen=256)
        self.pending = []
        self.commands = deque(maxlen=64)
        self.voices = []
        self.status_count = 0
        self.stream = sd.OutputStream(samplerate=rate, channels=1,
                                      dtype='float32', blocksize=block,
                                      latency='low', callback=self.callback)

    def play(self, name, strength=1.0):
        self.commands.append((name, min(1., max(0., strength))))

    def schedule(self, sample, monotonic_time):
        # PortAudio's stream clock and monotonic clock need not share an epoch.
        target = self.stream.time + (monotonic_time-time.monotonic())
        self.scheduled.append((target, sample))

    def reset(self):
        self.scheduled.clear()
        self.commands.clear()
        self.commands.append(('reset', 0))

    def callback(self, outdata, frames, timing, status):
        # Python/GIL and allocations here are acceptable ONLY for the spike.
        # Production C++ must use a bounded, real-time safe scheduler.
        if status:
            self.status_count += 1
        out = outdata[:, 0]
        out.fill(0)
        for _ in range(64):
            try:
                name, gain = self.commands.popleft()
            except IndexError:
                break
            if name == 'reset':
                self.voices.clear()
                self.pending.clear()
            else:
                if len(self.voices) >= 48:
                    self.voices.pop(0)
                self.voices.append((self.bank[name], 0, gain))
        remaining = []
        for sample, pos, gain in self.voices:
            n = min(frames, len(sample)-pos)
            out[:n] += sample[pos:pos+n]*gain
            if pos+n < len(sample):
                remaining.append((sample, pos+n, gain))
        # Place scheduled notes at the corresponding sample inside this output block.
        for _ in range(256):
            try:
                self.pending.append(self.scheduled.popleft())
            except IndexError:
                break
        future = []
        block_start = timing.outputBufferDacTime
        for target, sample in self.pending:
            offset = round((target-block_start)*self.rate)
            if offset >= frames:
                future.append((target,sample))
                continue
            if offset < -int(.15*self.rate):
                continue
            offset=max(0,offset)
            n=min(frames-offset,len(sample))
            out[offset:offset+n]+=sample[:n]
            if n<len(sample):
                remaining.append((sample,n,1.0))
        self.pending=future[-256:]
        self.voices = remaining[-48:]
        np.clip(out, -.75, .75, out=out)

    def __enter__(self):
        self.stream.start()
        return self

    def __exit__(self, *_):
        self.stream.abort()
        self.stream.close()
