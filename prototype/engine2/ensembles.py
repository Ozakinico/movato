"""Ensemble selection separate from genre and sound quality.
Program numbers are GM (zero-based). Order is lead / bass / accompaniment / optional colors.
Never duplicate a melody merely to fill an ensemble.
"""
PRESETS={
    "compact":(0,32,24),
    "chamber":(40,42,48,73,60),
    "orchestral":(40,43,48,73,68,60,61,46),
    "cinematic":(40,43,48,60,71,46,9,61),
    "electronic":(81,38,89,80,11),
}


def select_programs(preset="compact",custom=None,direct=None):
    programs=tuple(custom) if custom is not None else PRESETS[preset]
    if not 3<=len(programs)<=8 or len(set(programs))!=len(programs) or any(type(p) is not int or not 0<=p<128 for p in programs):
        raise ValueError("choose 3–8 distinct pitched GM programs")
    if direct is not None and (type(direct) is not int or not 0<=direct<128 or direct in programs):
        raise ValueError("direct melody requires a separate GM program not used by the generator")
    return programs


def melody_pitch(position,low=60,high=84):
    """Chromatic input, no guessed scale. Bounds may be supplied from the patch."""
    if not 0<=low<=high<=127:
        raise ValueError("invalid melody range")
    return round(low+(high-low)*max(0.,min(1.,position)))
