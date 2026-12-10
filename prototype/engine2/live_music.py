"""Optional expressive rendering of actual neural notes.

Keep attacks, durations, note count, lead contour and user notes intact.
Only revoice excessive exact unisons in supporting voices using local chord
evidence, and derive velocity from musical role, meter and intent.
"""
from dataclasses import replace
from collections import Counter
import math
from orchestration import RANGES,voice_role

def overlaps(a,b):
    return min(a.end,b.end)>max(a.start,b.start)+1e-8

def unison_metrics(notes,programs):
    if not programs:return dict(lead_notes=0,doubled_lead_notes=0,lead_unison_fraction=None)
    lead=[n for n in notes if n.program==programs[0] and not n.locked]
    support=[n for n in notes if n.program in programs[2:] and not n.locked]
    doubled=sum(any(n.pitch==m.pitch and abs(n.start-m.start)<=.025 for m in support) for n in lead)
    return dict(lead_notes=len(lead),doubled_lead_notes=doubled,
                lead_unison_fraction=doubled/len(lead) if lead else None)

def expressive_render(notes,programs,intent,seconds,*,section=None,harmony=(),theme=()):
    notes=tuple(notes)
    if not notes:return notes,dict(revoiced=0)
    beat=60/intent.bpm
    out=list(notes);changes=0
    lead=[n for n in notes if n.program==programs[0]]
    protected={(n.program,round(n.start,2),n.pitch) for n in theme}
    previous={}
    for i in sorted(range(len(notes)),key=lambda i:(notes[i].start,notes[i].program,notes[i].pitch)):
        n=out[i];role=voice_role(n.program,programs)
        if n.locked or role not in ('lead','bass','harmony','color'):continue
        if role in ('harmony','color') and (n.program,round(n.start,2),n.pitch) not in protected:
            shadows=[m for m in lead if m.pitch==n.pitch and abs(m.start-n.start)<=.025]
            # A climax may deliberately retain some accents in unison.
            accent=abs(n.start/(2*beat)-round(n.start/(2*beat)))<.035
            if shadows and not (section=='climax' and accent):
                local=[m for j,m in enumerate(out) if j!=i and overlaps(n,m) and m.program in programs and m.pitch!=n.pitch]
                pcs={m.pitch%12 for m in local}
                if harmony:
                    pcs.update(harmony[min(len(harmony)-1,max(0,int(n.start/(2*beat))))])
                # Fall back to octave displacement if harmonic evidence is weak.
                pcs.add(n.pitch%12)
                lo,hi=RANGES.get(n.program,(45,88))
                candidates=[p for p in range(lo,hi+1) if p in range(n.pitch-12,n.pitch+13)
                    and p%12 in pcs and all(p!=m.pitch for m in lead if overlaps(n,m))
                    and not any(j!=i and m.program==n.program and m.pitch==p and overlaps(n,m) for j,m in enumerate(out))]
                if candidates:
                    target=previous.get(n.program,n.pitch-5)
                    def cost(p):
                        return (.22*abs(p-n.pitch)+.12*abs(p-target)+
                            (2.5 if p%12==n.pitch%12 else 0.)+
                            sum(.65 for m in local if abs(p-m.pitch) in (0,1,2)))
                    p=min(candidates,key=lambda p:(cost(p),p))
                    n=replace(n,pitch=p);changes+=1
        previous[n.program]=n.pitch
        # Musical accents + small phrase arc, separate from CC11 continuous expression.
        pos=n.start/beat
        accent=6 if abs(pos/4-round(pos/4))<.04 else 3 if abs(pos-round(pos))<.045 else -2
        arc=math.sin(math.pi*min(1.,max(0.,n.start/max(seconds,.01))))
        role_gain={'lead':6,'bass':-1,'harmony':-8,'color':-4}[role]
        contour=3 if n.pitch>notes[i].pitch else 0
        velocity=round(n.velocity+role_gain+accent+5*arc+16*(intent.energy-.5)+contour)
        out[i]=replace(n,velocity=max(1,min(127,velocity)))
    return tuple(sorted(out,key=lambda n:(n.start,n.program,n.pitch))),dict(revoiced=changes)
