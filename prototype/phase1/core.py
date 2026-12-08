"""Pure, hardware-independent interaction logic; seconds on a monotonic clock."""
from dataclasses import dataclass, field
from statistics import median


@dataclass
class Session:
    state: str = 'STANDBY'
    taps: list[float] = field(default_factory=list)
    deadline: float | None = None
    bpm: float | None = None
    held_since: float | None = None
    armed_at: float | None = None

    def reset(self):
        self.state = 'STANDBY'
        self.taps.clear()
        self.deadline = self.bpm = self.held_since = self.armed_at = None

    def pose(self, now, ready, tracked=True):
        if self.state == 'PERFORMING':
            return
        if not tracked:
            self.reset()
            return
        if self.state == 'STANDBY':
            if not ready:
                self.held_since = None
            elif self.held_since is None:
                self.held_since = now
            elif now - self.held_since >= 0.45:
                self.state, self.armed_at = 'ARMED', now
        elif self.state == 'ARMED' and now - self.armed_at > 4:
            self.reset()
        elif self.state == 'COUNT_IN' and now - self.taps[-1] > 1.5:
            self.reset()

    def hit(self, now):
        if self.state == 'PERFORMING':
            return 'drum'
        if self.state not in ('ARMED', 'COUNT_IN'):
            return None
        if self.taps and now - self.taps[-1] < 0.12:
            return None
        if self.taps and not 0.28 <= now - self.taps[-1] <= 1.4:
            self.taps.clear()
        self.taps.append(now)
        self.state = 'COUNT_IN'
        if len(self.taps) == 4:
            gaps = [b-a for a,b in zip(self.taps, self.taps[1:])]
            period = median(gaps)
            if max(abs(g-period) for g in gaps) <= 0.18 * period:
                self.bpm = 60 / period
                self.deadline = now + period
                self.state = 'SCHEDULED'
            else:
                self.taps = [now]
        return None

    def tick(self, now):
        if self.state == 'SCHEDULED' and now >= self.deadline:
            self.state = 'PERFORMING'
            return 'start'
        return None


@dataclass
class Strike:
    """Detect downward movement followed by a deceleration/reversal."""
    last: tuple[float, float] | None = None
    peak: float = 0.0
    last_hit: float = -1e9

    def update(self, now, y, tracked=True):
        if not tracked:
            self.last = None
            self.peak = 0.0
            return None
        if self.last is None:
            self.last = (now, y)
            return None
        t, old_y = self.last
        self.last = (now, y)
        dt = now - t
        if not 0 < dt <= 0.16:
            self.peak = 0.0
            return None
        speed = (y-old_y)/dt
        if speed >= 1.4:
            self.peak = max(self.peak, speed)
        elif self.peak and speed <= 0.30:
            strength, self.peak = self.peak, 0.0
            if now - self.last_hit >= 0.16:
                self.last_hit = now
                return min(1.0, max(0.2, strength / 5))
        elif speed < 0.8:
            self.peak = 0.0
        return None
