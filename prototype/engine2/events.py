"""Canonical note events in real seconds; preserve user events independently of model tokenization."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Event:
    start: float
    duration: float
    pitch: int
    program: int
    velocity: int = 80
    locked: bool = False

    @property
    def end(self):
        return self.start + self.duration

    def __post_init__(self):
        if not math.isfinite(self.start) or not math.isfinite(self.duration):
            raise ValueError("non-finite note time")
        if self.start < 0 or self.duration <= 0:
            raise ValueError("invalid note time")
        if type(self.pitch) is not int or type(self.program) is not int or not 0 <= self.pitch <= 127 or not 0 <= self.program <= 128:
            raise ValueError("invalid MIDI pitch or program")
        if type(self.velocity) is not int or not 1 <= self.velocity <= 127:
            raise ValueError("invalid velocity")
