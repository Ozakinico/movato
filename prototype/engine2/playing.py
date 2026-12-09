"""Choose playable articulations before the audio callback. Preserve explicit notes.
All time and pitch changes apply only to generated accompaniment.
"""
from dataclasses import dataclass,replace
from collections import defaultdict,Counter
import math

STYLES=frozenset(("sustain","legato","staccato","marcato","pizzicato","tenuto","tremolo","normal"))


@dataclass(frozen=True)
class Played:
    note: object
    style: str


def family(program):
    if program==128: return "drums"
    if 0<=program<=7: return "keys"
    if 8<=program<=15: return "mallets"
    if 24<=program<=31: return "guitar"
    if 32<=program<=39: return "bass"
    if 40<=program<=45 or 48<=program<=51: return "strings"
    if program==46: return "harp"
    if program==47: return "mallets"
    if 52<=program<=54: return "voice"
    if 56<=program<=63: return "brass"
    if 64<=program<=79: return "winds"
    if 88<=program<=95: return "pad"
    return "other"


def choose_style(note,previous,next_note,intent,available):
    f=family(note.program)
    beat=60/intent.bpm
    length=note.duration/beat
    connected=next_note is not None and abs(next_note.start-note.end)<.12*beat and next_note.pitch!=note.pitch
    arriving=previous is not None and abs(note.start-previous.end)<.12*beat and previous.pitch!=note.pitch
    if f in ("strings","brass","winds"):
        if length<=.55 and intent.articulation>=.55:
            preferred=("pizzicato","staccato","marcato","normal","sustain") if f=="strings" and intent.energy<.48 else ("staccato","marcato","normal","sustain")
        elif intent.energy>.72 and note.velocity>=80 and length<=1.1:
            preferred=("marcato","staccato","tenuto","sustain","normal")
        elif length>=1.8 and f=="strings" and intent.tension>.80:
            preferred=("tremolo","sustain","tenuto","normal")
        elif (connected or arriving) and intent.articulation<.58 and intent.flow>=.4:
            preferred=("legato","sustain","tenuto","normal")
        else:
            preferred=("sustain","tenuto","normal","legato")
    elif f in ("keys","guitar","bass","mallets"):
        preferred=("staccato","normal","tenuto","sustain") if length<.65 and intent.articulation>.65 else ("normal","tenuto","sustain")
    else:
        preferred=("normal","sustain")
    return next((x for x in preferred if x in available),None)


def _fit(note,patch):
    if patch is None:
        return note
    low,high=patch.playable
    keys=set(patch.keyswitches.values())
    if low<=note.pitch<=high and note.pitch not in keys:
        return note
    if note.locked:
        raise ValueError("locked note is outside selected SFZ playable range")
    candidates=[p for p in range(low,high+1) if p%12==note.pitch%12 and p not in keys]
    # A sample cannot play this pitch class. Omit generated note, never a locked one.
    if not candidates:
        return None
    return replace(note,pitch=min(candidates,key=lambda p:(abs(p-note.pitch),p)))


def plan_playing(notes,intent,patches=None,*,approximate=True,fit=True):
    """One note/one articulation, no doubled layers. SF2 approximates short styles.
    Polyphonic onset groups select one common style; renderer defers changes while
    another note is sounding. Never infer a real legato transition from SF2.
    """
    patches=patches or {}
    by_program=defaultdict(list)
    for n in notes:
        candidate=_fit(n,patches.get(n.program))
        if not fit and candidate!=n:
            raise ValueError('exact playback requires all pitches in the declared playable range')
        n=candidate
        if n is not None:
            by_program[n.program].append(n)
    result=[]
    for p,group in by_program.items():
        group.sort(key=lambda n:(n.start,not n.locked,n.pitch))
        patch=patches.get(p)
        default=patch.default_style if patch else "normal"
        available=set(patch.keyswitches) if patch and patch.keyswitches else ({"normal"} if patch else {"normal","staccato","tenuto","sustain","marcato"})
        i=0
        last=None
        while i<len(group):
            j=i+1
            while j<len(group) and abs(group[j].start-group[i].start)<.001:
                j+=1
            chord=group[i:j]
            upcoming=group[j] if j<len(group) else None
            representative=max(chord,key=lambda n:(n.duration,n.velocity,n.pitch))
            style=default if any(n.locked for n in chord) else choose_style(representative,last,upcoming,intent,available) or default
            # Connected polyphonic notes cannot be reliably switched by a mono legato patch.
            if len(chord)>1 and style=="legato":
                style="sustain" if "sustain" in available else default
            for n in chord:
                if approximate and not n.locked and patch is None and p!=128:
                    # No false claim of sample articulation: only conservative timing/velocity approximation.
                    if style=="staccato":
                        n=replace(n,duration=min(n.duration,max(.018,n.duration*.72)))
                    elif style=="marcato":
                        n=replace(n,velocity=min(127,round(n.velocity*1.08)))
                result.append(Played(n,style))
            last=representative
            i=j
    # Octave fitting can produce overlapping identical pitches. Preserve all explicit
    # notes, remove generated collisions; never silently discard a locked note.
    out=[x for x in result if x.note.locked]
    for x in sorted((x for x in result if not x.note.locked),key=lambda x:(x.note.start,x.note.program,x.note.pitch)):
        n=x.note
        if any(y.note.program==n.program and y.note.pitch==n.pitch and
               min(y.note.end,n.end)>max(y.note.start,n.start)+1e-9 for y in out):
            continue
        out.append(x)
    return sorted(out,key=lambda x:(x.note.start,x.note.program,x.note.pitch))


def expression_values(intent):
    # Expression is separate from note density and velocity. CC1 only for opt-in SFZ.
    return round(28+91*intent.energy),max(0,min(127,round(58+66*intent.energy+12*(intent.presence-.5))))


class ExpressionThrottle:
    def __init__(self,interval=.10):
        self.interval=interval
        self.reset()

    def reset(self):
        self.last=-math.inf
        self.values=None

    def update(self,now,intent):
        if now-self.last<self.interval:
            return None
        target=expression_values(intent)
        values=target if self.values is None else tuple(round(a+(b-a)*.35) for a,b in zip(self.values,target))
        # Deadband should not prevent convergence for small changes.
        values=tuple(b if abs(a-b)<=2 else a for a,b in zip(values,target))
        if values==self.values:
            return None
        self.last=now
        self.values=values
        return values
