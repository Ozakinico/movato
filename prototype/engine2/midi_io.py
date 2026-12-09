"""Read/write real-time events and General MIDI programs using mido."""
from collections import defaultdict, deque
from pathlib import Path
import mido
from events import Event


def read_midi(path, locked=False):
    mid = mido.MidiFile(str(path))
    if mid.type == 2:
        raise ValueError("independent MIDI sequences (type 2) are unsupported")
    now = 0.
    programs = defaultdict(int)
    active = defaultdict(deque)
    result = []
    for msg in mid:
        now += msg.time
        if msg.type == "program_change":
            programs[msg.channel] = msg.program
        elif msg.type == "note_on" and msg.velocity > 0:
            active[(msg.channel,msg.note)].append(
                (now, 128 if msg.channel == 9 else programs[msg.channel], msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            q = active[(msg.channel,msg.note)]
            if q:
                start,program,vel = q.popleft()
                result.append(Event(start,max(.001,now-start),msg.note,program,vel,locked))
    return sorted(result,key=lambda n:(n.start,n.program,n.pitch))


def write_midi(path, notes, bpm=120, *, controls=()):
    # Use one channel per program, with drums on 9. The real times remain independent of BPM.
    import math
    notes=tuple(notes)
    controls=tuple(controls)
    for time,program,number,value in controls:
        if not math.isfinite(time) or time<0 or type(program) is not int or not 0<=program<128 or type(number) is not int or not 0<=number<=127 or type(value) is not int or not 0<=value<=127:
            raise ValueError('invalid MIDI control event')
    if not math.isfinite(bpm) or bpm <= 0:
        raise ValueError("BPM must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    mid = mido.MidiFile(type=1,ticks_per_beat=960)
    tempo = mido.bpm2tempo(bpm)
    meta = mido.MidiTrack()
    mid.tracks.append(meta)
    meta.append(mido.MetaMessage("set_tempo",tempo=tempo,time=0))
    # Reject ambiguous overlapping same-program/same-pitch events rather than silently
    # corrupting a locked note. The current format intentionally uses one channel per program.
    last_end={}
    for n in sorted(notes,key=lambda n:(n.start,n.program,n.pitch)):
        key=(n.program,n.pitch)
        if n.start < last_end.get(key,-1)-1e-9:
            raise ValueError(f'overlapping identical MIDI pitch/program: {key}; separate original channels before export')
        last_end[key]=n.end
    programs = sorted({n.program for n in notes if n.program != 128})
    if len(programs)>15:
        raise ValueError("MIDI supports only 15 pitched channels in this format")
    channels = dict(zip(programs,[i for i in range(16) if i!=9]))
    if any(n.program==128 for n in notes):
        channels[128]=9
    def tick(t):
        return round(mido.second2tick(t,mid.ticks_per_beat,tempo))
    for program, channel in channels.items():
        track=mido.MidiTrack()
        mid.tracks.append(track)
        if program!=128:
            track.append(mido.Message("program_change",program=program,channel=channel,time=0))
        events=[]
        for n in notes:
            if n.program!=program:
                continue
            a,b=tick(n.start),max(tick(n.start)+1,tick(n.end))
            events.append((a,2,n.pitch,n.velocity))
            events.append((b,0,n.pitch,0))
        for time,p,number,value in controls:
            if p==program:events.append((tick(time),1,number,value))
        last=0
        for t,kind,pitch,v in sorted(events):
            if kind==1:track.append(mido.Message('control_change',channel=channel,control=pitch,value=v,time=t-last))
            else:track.append(mido.Message('note_on' if kind==2 else 'note_off',channel=channel,note=pitch,velocity=v,time=t-last))
            last=t
    mid.save(str(path))
