"""Optional color voices for fallback, from actual sounding harmony.
No extra model, fixed chord progression or copies of existing notes."""
from events import Event
from orchestration import pitch_candidates
from arrangement import overlaps,collision_cost

def add_colors(notes,programs,intent,seconds):
    notes=list(notes)
    if len(programs)<=3 or intent.energy<.5 or intent.density<.45: return notes
    beat=60/intent.bpm
    colors=programs[3:3+max(1,round((len(programs)-3)*intent.energy))]
    lead=[n for n in notes if n.program==programs[0]]
    harmony=[n for n in notes if n.program in programs[1:3]]
    for i,program in enumerate(colors):
        # Enter on a melodic gap or a sustained lead, never all together.
        start=(1+i*.5)*beat
        if start>=seconds-.15: break
        duration=min(beat*(.45+.45*intent.flow),seconds-start)
        sounding=[n for n in harmony if n.start<=start<n.end]
        if not sounding: continue
        existing=[n for n in notes if n.start<start+duration and n.end>start]
        if any(n.start<=start<n.start+.20*beat for n in lead): continue
        pitch_pool=[]
        for pc in {n.pitch%12 for n in sounding}:
            prototype=Event(start,duration,60+pc,program,round(36+30*intent.energy))
            for pitch in pitch_candidates(prototype,programs):
                n=Event(start,duration,pitch,program,prototype.velocity)
                if any(n.pitch==x.pitch for x in existing): continue
                cost=sum(collision_cost(n,x) for x in existing)
                pitch_pool.append((cost+.035*abs(pitch-(72-i*2)),pitch,n))
        if pitch_pool:
            cost,_,n=min(pitch_pool,key=lambda x:(x[0],x[1]))
            if cost<1.8: notes.append(n)
    return notes
