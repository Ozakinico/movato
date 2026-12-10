"""Opt-in note dispatch trace, not a microphone recording.
Callback pushes small tuples; all serialization happens on the control thread.
No camera frames, device identifiers or personal calibration data saved."""
from queue import SimpleQueue,Empty
from pathlib import Path
from dataclasses import asdict
import json
from events import Event

def recording_paths(base):
    """Keep dispatch and MIDI output naming in one place."""
    base=Path(base)
    return base.with_suffix(".json"),base.with_suffix(".mid")

def validate_output_paths(log,record):
    """Fail before opening camera/audio; compare resolved paths and existing aliases."""
    if record is None:
        return
    log=Path(log)
    for path in recording_paths(record):
        if log.resolve()==path.resolve() or (log.exists() and path.exists() and log.samefile(path)):
            raise ValueError(f"--log and --record output overlap: {path}. Use distinct names (e.g. trial-perf.json and trial).")

class Recorder:
    def __init__(self):
        self.queue=SimpleQueue()
        self.active={}
        self.notes=[]
        self.controls=[]
        self.cc_events=[]
        self.origin=None
        self.end=None
        self.last_control=None
    def event(self,t,kind,program,pitch,velocity=0,direct=False):
        self.queue.put((t,kind,program,pitch,velocity,direct))
    def observe(self,t,intent,state):
        if self.last_control is None or t-self.last_control>=.2:
            self.controls.append({"time":t,"state":state,"intent":asdict(intent)})
            self.last_control=t
    def drain(self):
        while True:
            try: t,kind,p,pitch,v,direct=self.queue.get_nowait()
            except Empty: break
            self.end=t if self.end is None else max(self.end,t)
            key=(p,pitch)
            if kind=="on":
                if self.origin is None: self.origin=t
                self.close_note(key,t)
                self.active[key]=(t,v,direct)
            elif kind=="off": self.close_note(key,t)
            elif kind=="cc" and pitch==11 and p!=128:self.cc_events.append((t,p,pitch,v))
            elif kind=="end":
                for key in list(self.active): self.close_note(key,t)
    def close_note(self,key,t):
        start=self.active.pop(key,None)
        if start is not None and t>start[0]:
            self.notes.append(Event(max(0.,start[0]-self.origin),t-start[0],key[1],key[0],start[1],start[2]))
    def save(self,base,metadata=None):
        self.drain()
        # End-of-stream dispatch closes outstanding notes; no fabricated audio tail.
        if self.end is not None:
            for key in list(self.active): self.close_note(key,self.end)
        notes=sorted(self.notes,key=lambda n:(n.start,n.program,n.pitch))
        base=Path(base);base.parent.mkdir(parents=True,exist_ok=True)
        # Intent timestamps are monotonic-relative to the first control sample,
        # separate from the PortAudio clock used for note times.
        t0=self.controls[0]["time"] if self.controls else 0.
        controls=[{**c,"time":c["time"]-t0} for c in self.controls]
        # Keep only controls of actually recorded instruments; collapse pre-roll
        # to the last value per channel at the first note.
        initial={};cc=[]
        programs={n.program for n in notes}
        if self.origin is not None:
            for t,p,number,value in self.cc_events:
                if p not in programs:continue
                if t<=self.origin:initial[p,number]=value
                else:cc.append((t-self.origin,p,number,value))
            cc=[(0.,p,n,v) for (p,n),v in initial.items()]+cc
        meta={"format":"movato-dispatch-v1","time_basis":"PortAudio scheduled DAC time; not measured acoustic output",
              "controls_time_basis":"relative control clock; not sample-aligned",
              "metadata":metadata or {},"notes":[asdict(n) for n in notes],"controls":controls,
              "dispatch_cc11":[dict(start=t,program=p,controller=n,value=v) for t,p,n,v in cc]}
        dispatch_path,midi_path=recording_paths(base)
        dispatch_path.write_text(json.dumps(meta,indent=2),encoding="utf-8")
        if notes:
            from midi_io import write_midi
            write_midi(midi_path,notes,120.,controls=cc)
        return len(notes)

def read_recording(path):
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format")!="movato-dispatch-v1": raise ValueError("unsupported recording")
    return tuple(Event(**n) for n in data["notes"])
