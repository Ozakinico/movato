# Extracted from MIDI-GPT inference/config.py (MIT; see vendor/licenses).
# Upstream revision e8516c280c002e924479ffc099c910e2679a9a75. Only pitch/rhythm control utilities are included.
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any

# Preset scales for TrackPrompt.controls["pitch_mask"]["scale"] — semitone
# intervals from the root (pitch class 0-11), applied mod 12 across every
# octave. Root defaults to 0 (C) when unset.
PITCH_SCALE_PRESETS: dict[str, tuple[int, ...]] = {
    "chromatic": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "natural_minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic_minor": (0, 2, 3, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    "major_pentatonic": (0, 2, 4, 7, 9),
    "minor_pentatonic": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
    "whole_tone": (0, 2, 4, 6, 8, 10),
}


def resolve_pitch_allow_set(pitch_mask: dict[str, Any] | None) -> set[int] | None:
    """Resolve a `pitch_mask` control dict to the hard set of allowed MIDI
    pitches (0-127), or None if the dict places no hard restriction (e.g. it
    only carries a `shape`). Precedence when multiple keys are given:
    `pitches` (explicit allow-list) > `scale`+`root` (preset) > `pitch_classes`.

    Raises ValueError on an unknown scale name — callers (validation.py)
    should surface that as a RequestValidationError.
    """
    if not pitch_mask:
        return None
    if "pitches" in pitch_mask:
        return {int(p) for p in pitch_mask["pitches"] if 0 <= int(p) <= 127}
    pitch_classes: set[int] | None = None
    if "scale" in pitch_mask:
        name = pitch_mask["scale"]
        if name not in PITCH_SCALE_PRESETS:
            raise ValueError(
                f"unknown scale preset {name!r} (known: {sorted(PITCH_SCALE_PRESETS)})"
            )
        root = int(pitch_mask.get("root", 0)) % 12
        pitch_classes = {(root + iv) % 12 for iv in PITCH_SCALE_PRESETS[name]}
    elif "pitch_classes" in pitch_mask:
        pitch_classes = {int(pc) % 12 for pc in pitch_mask["pitch_classes"]}
    if pitch_classes is None:
        return None
    return {p for p in range(128) if p % 12 in pitch_classes}


def pitch_shape_weight(shape: dict[str, Any] | None, pitch: int) -> float:
    """Soft probability-shaping weight for one MIDI pitch, given a
    `pitch_mask["shape"]` dict. Multiplied into the sampling distribution
    (post hard-mask) and renormalized — never zeroes out a pitch the hard
    mask already allowed unless `type` is "uniform" and `pitch` falls
    outside [min, max].

    `{"type": "uniform", "min": lo, "max": hi}` — flat weight inside
    [lo, hi], 0.0 outside (a soft register clamp — equivalent to a hard
    min/max restriction once multiplied in).
    `{"type": "normal", "mean": m, "std": s}` — Gaussian weight centered on
    `mean`, never reaches exactly 0 (a soft register preference).
    """
    if not shape:
        return 1.0
    stype = shape.get("type")
    if stype == "uniform":
        lo = int(shape.get("min", 0))
        hi = int(shape.get("max", 127))
        return 1.0 if lo <= pitch <= hi else 0.0
    if stype == "normal":
        mean = float(shape.get("mean", 60.0))
        std = float(shape.get("std", 12.0)) or 1e-6
        return math.exp(-0.5 * ((pitch - mean) / std) ** 2)
    raise ValueError(f"unknown pitch_mask shape type {stype!r} (known: 'uniform', 'normal')")


def validate_pitch_mask(pitch_mask: dict[str, Any]) -> None:
    """Structural validation for a `pitch_mask` control dict — raises
    ValueError on anything malformed. Called from validation.py so bad
    input surfaces as a RequestValidationError instead of an opaque
    grammar-collapse deep in sampling.
    """
    known_keys = {"pitches", "scale", "root", "pitch_classes", "shape"}
    unknown = set(pitch_mask) - known_keys
    if unknown:
        raise ValueError(f"pitch_mask: unknown key(s) {sorted(unknown)} (known: {sorted(known_keys)})")
    if "pitches" in pitch_mask:
        for p in pitch_mask["pitches"]:
            if not (0 <= int(p) <= 127):
                raise ValueError(f"pitch_mask.pitches: {p} out of MIDI range [0, 127]")
    if "scale" in pitch_mask and "pitch_classes" in pitch_mask:
        raise ValueError("pitch_mask: 'scale' and 'pitch_classes' are mutually exclusive")
    allow_set = resolve_pitch_allow_set(pitch_mask)  # raises on unknown scale name
    if allow_set is not None and not allow_set:
        raise ValueError("pitch_mask: resolves to zero allowed pitches")
    shape = pitch_mask.get("shape")
    if shape is not None:
        if not isinstance(shape, dict) or "type" not in shape:
            raise ValueError("pitch_mask.shape must be a dict with a 'type' key")
        pitch_shape_weight(shape, 60)  # raises on unknown type / bad values
        if shape.get("type") == "uniform" and int(shape.get("min", 0)) > int(shape.get("max", 127)):
            raise ValueError("pitch_mask.shape: min must be <= max")


# Named grid subdivisions for TrackPrompt.controls["rhythm_mask"]["grid"]["unit"]
# — expressed as a fraction of one quarter note. Actual tick spacing is
# derived at runtime as round(encoder resolution (ticks/quarter) * fraction),
# since resolution is checkpoint-specific.
GRID_UNIT_FRACTIONS: dict[str, float] = {
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "sixteenth": 0.25,
    "quarter_triplet": 1.0 / 3,
    "eighth_triplet": 1.0 / 6,
    "sixteenth_triplet": 1.0 / 12,
}


def resolve_rhythm_schedule(rhythm_mask: dict[str, Any]) -> list[tuple[int, int]]:
    """Resolve `rhythm_mask["positions"]` to a sorted [(tick, polyphony), ...]
    schedule. Raises ValueError on malformed/duplicate/non-zero-starting
    schedules — the grammar always emits an implicit note at tick 0 to open
    a bar (there is no token for "silence until tick N"), so a hard rhythm
    schedule that doesn't start at 0 can never be satisfied.
    """
    entries = rhythm_mask.get("positions")
    if not entries:
        raise ValueError("rhythm_mask.positions must be a non-empty list")
    out: list[tuple[int, int]] = []
    seen_pos: set[int] = set()
    for e in entries:
        pos = int(e["pos"])
        poly = int(e.get("polyphony", 1))
        if pos < 0:
            raise ValueError(f"rhythm_mask.positions: pos {pos} must be >= 0")
        if poly < 1:
            raise ValueError(f"rhythm_mask.positions: polyphony {poly} must be >= 1 (pos={pos})")
        if pos in seen_pos:
            raise ValueError(f"rhythm_mask.positions: duplicate pos {pos}")
        seen_pos.add(pos)
        out.append((pos, poly))
    out.sort(key=lambda t: t[0])
    if out[0][0] != 0:
        raise ValueError(
            "rhythm_mask.positions: first entry must be at pos=0 — every bar "
            "opens with an implicit note at tick 0, there is no token for "
            "leading silence within a bar"
        )
    return out


def rhythm_grid_step_ticks(grid: dict[str, Any], resolution: int) -> int:
    unit = grid.get("unit")
    if unit not in GRID_UNIT_FRACTIONS:
        raise ValueError(f"rhythm_mask.grid: unknown unit {unit!r} (known: {sorted(GRID_UNIT_FRACTIONS)})")
    step = round(resolution * GRID_UNIT_FRACTIONS[unit])
    return max(1, step)


def rhythm_grid_weight(grid: dict[str, Any], resolution: int, tick: int) -> float:
    """Soft grid-alignment weight for one TimeAbsolutePos tick value.
    strength=1.0 zeroes out every off-grid tick (a soft quantize-to-grid,
    equivalent to a hard restriction once multiplied in); strength=0.0 is a
    no-op (uniform); values in between partially suppress off-grid ticks.
    """
    strength = float(grid.get("strength", 1.0))
    if not (0.0 <= strength <= 1.0):
        raise ValueError(f"rhythm_mask.grid.strength must be in [0, 1] (got {strength})")
    step = rhythm_grid_step_ticks(grid, resolution)
    return 1.0 if tick % step == 0 else max(0.0, 1.0 - strength)


def validate_rhythm_mask(rhythm_mask: dict[str, Any]) -> None:
    """Structural validation for a `rhythm_mask` control dict — raises
    ValueError on anything malformed. Domain-size bounds (pos < the
    checkpoint's TimeAbsolutePos width) are checked in validation.py, which
    has access to the encoder config; this function only checks shape.
    """
    known_keys = {"positions", "grid"}
    unknown = set(rhythm_mask) - known_keys
    if unknown:
        raise ValueError(f"rhythm_mask: unknown key(s) {sorted(unknown)} (known: {sorted(known_keys)})")
    if "positions" in rhythm_mask and "grid" in rhythm_mask:
        raise ValueError(
            "rhythm_mask: 'positions' (hard, exact rhythm) and 'grid' (soft, "
            "grid bias) are mutually exclusive"
        )
    if "positions" in rhythm_mask:
        resolve_rhythm_schedule(rhythm_mask)  # raises on malformed schedule
    elif "grid" in rhythm_mask:
        grid = rhythm_mask["grid"]
        if not isinstance(grid, dict) or "unit" not in grid:
            raise ValueError("rhythm_mask.grid must be a dict with a 'unit' key")
        rhythm_grid_weight(grid, resolution=12, tick=0)  # raises on bad unit/strength
    else:
        raise ValueError("rhythm_mask: must set one of 'positions' or 'grid'")


