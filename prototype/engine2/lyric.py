"""Melodic voice planning in beats, separate from texture and instrumentation.
Relative motif identity, long-range phrase targets and connective note values.
Only generated score notes are changed. No external melody or fixed song form.
"""
from dataclasses import replace
from collections import defaultdict
import math

def singing(p):
    return p.flow>=.60 and p.articulation<=.52 and p.drive<.78

def shape_cell(cell,p,pos,length):
    """Choose a rhythmic partition from the subject, not its raw short notes.
    A lyrical subject has a held structural tone and subordinate moving notes.
    Short attacks remain available for deliberate rhythm-oriented expression."""
    if not cell or not singing(p):return cell
    n=len(cell)
    first=cell[0]
    # Keep pickup if musically meaningful, not an arbitrary neural delay.
    start=min(.5,first.time) if pos==0 else 0.
    # Select a small number of structural notes from the contour.
    count=min(n,3 if p.density<.52 else 4)
    indices=sorted(set(round(i*(n-1)/max(1,count-1)) for i in range(count)))
    chosen=[cell[i] for i in indices]
    # Fit durations to a local phrase, giving the last or first structural
    # tone more room. Score variable subdivisions rather than fixed melody.
    breath=.25 if pos==length-1 else 0.
    end=4.-breath
    if len(chosen)==1:return (replace(first,time=start,length=end-start),)
    candidates=[]
    def search(ts):
        if len(ts)==len(chosen):
            gaps=[b-a for a,b in zip(ts,ts[1:]+[end])]
            if min(gaps)<.5 or max(gaps)<1.25:return
            original=[(c.time-first.time)/max(.5,cell[-1].time-first.time) for c in chosen]
            expected=[start+x*(end-start-1.) for x in original]
            score=sum(abs(t-x)*.40 for t,x in zip(ts,expected))
            score+=.18*sum(abs(a-b)<.01 for a,b in zip(gaps,gaps[1:]))
            score-=.45*min(2.,gaps[-1]) if pos==length-1 else .28*min(2.,gaps[0])
            score+=.25*sum(abs(t-round(t))>.01 for t in ts)
            candidates.append((score,tuple(ts),gaps))
            return
        for delta in (.5,.75,1.,1.25,1.5,1.75,2.,2.5):
            t=ts[-1]+delta
            if t<=end-.5*(len(chosen)-len(ts)):search(ts+[t])
    search([start])
    if not candidates:return tuple(chosen)
    _,ts,gaps=min(candidates,key=lambda x:(x[0],x[1]))
    return tuple(replace(c,time=t,length=d) for c,t,d in zip(chosen,ts,gaps))

def melodic_line(cell,p,plan,pos,chords,scale,tonic,lo,hi,previous,anchor,center,finish=False):
    """Bounded beam search over the complete local line. Look ahead at its
    cadence and phrase arc rather than making independent greedy note choices.
    State contains prior pitch, previous interval and cost. No random chord
    changes and no modification of explicit human notes."""
    if not cell:return ()
    lyrical=singing(p)
    last_bar=pos==plan.length-1 or finish
    # A multi-bar phrase has an intended destination and a single broad arc.
    progress=(pos+.55)/plan.length
    arc=math.sin(math.pi*min(1.,progress))
    goal=center+(3.+5.*p.width)*arc if plan.state in ('build','expand') else center+3.*arc
    if last_bar:goal=center-1.
    if finish:goal=center-2.
    beams=[(0.,(),previous,0)]
    for i,c in enumerate(cell):
        next_t=cell[i+1].time if i+1<len(cell) else 4.
        ch=chords[0 if c.time<2 else 1]
        structural=c.time%1==0 or i==len(cell)-1 or c.length>=1.25
        allowed=set(ch.pcs if structural else tuple(scale)+ch.pcs)
        crosses=c.time<2<next_t and lyrical
        if crosses:
            common=allowed&set(chords[1].pcs)
            if common:allowed=common
        if finish and i==len(cell)-1:allowed={tonic}
        opts=[q for q in range(lo,hi+1) if q%12 in allowed]
        if not opts:opts=[q for q in range(lo,hi+1) if q%12 in ch.pcs]
        target=anchor+.78*c.interval+(goal-center)*.65
        if i==len(cell)-1:target=.6*target+.4*goal
        candidates=[]
        for cost,seq,prev,prev_step in beams:
            for pitch in opts:
                step=pitch-prev
                # Stepwise continuity, occasional meaningful leap, then
                # compensating motion. Repetition is allowed for a tied tone.
                penalty=.42*abs(pitch-target)+.22*abs(step)+.12*abs(pitch-goal)
                penalty+=max(0,abs(step)-5)*.55
                if abs(prev_step)>=5 and (step*prev_step>0 or abs(step)>4):penalty+=1.6
                if step==0:penalty+=.65 if i else .12
                if last_bar and i==len(cell)-1:
                    penalty+=.32*abs(pitch-goal)
                    if pitch%12==ch.root:penalty-=.75
                    if plan.state in ('return','release') and pitch%12==tonic:penalty-=.55
                # Weak nonchord tones must continue toward a chord tone.
                if seq and seq[-1][0]%12 not in chords[0 if cell[i-1].time<2 else 1].pcs:
                    if abs(step)>2:penalty+=2.8
                    if pitch%12 not in ch.pcs:penalty+=1.1
                # High-flow notes retain almost all available duration. Allow
                # common tones to span a change instead of chopping at beat two.
                avail=next_t-c.time
                if c.time<2 and pitch%12 not in chords[1].pcs:avail=min(avail,2-c.time)
                if lyrical:
                    duration=max(.06,min(avail,c.length)*(.97 if i<len(cell)-1 else .94))
                    penalty+=1.8*max(0.,min(next_t-c.time,c.length)-duration-.10)
                else:
                    duration=max(.06,min(avail,c.length*(.85+.35*p.flow))*(.64+.34*p.flow)*(1-.20*p.articulation))
                if finish and i==len(cell)-1:duration=min(1.9,4-c.time)
                candidates.append((cost+penalty,seq+((pitch,duration),),pitch,step))
        beams=sorted(candidates,key=lambda x:(x[0],x[1]))[:18]
    return beams[0][1]

def connect_score(notes,trace,bpm):
    """Offline tie of contiguous generated tones only in lyrical sustained roles.
    No onset quantization or locked note modification. Same-program and pitch
    across a boundary is one sustained MIDI note, not two bow attacks."""
    beat=60/bpm
    duration=4*beat
    grouped=defaultdict(list)
    for n in notes:grouped[(n.program,n.pitch)].append(n)
    def row(n):
        i=min(len(trace)-1,max(0,int((n.start+1e-7)/duration)))
        return trace[i]
    def eligible(n):
        if n.locked or n.program==128:return False
        r=row(n);p=r.get('palette',{})
        return p.get('flow',0)>=.60 and p.get('articulation',1)<=.52 and r.get('roles',{}).get(n.program) in ('lead','inner','bass','support','double')
    out=[]
    for group in grouped.values():
        group.sort(key=lambda n:n.start)
        kept=[]
        for n in group:
            prev=kept[-1] if kept else None
            if prev and eligible(prev) and eligible(n) and abs(prev.end-n.start)<=.09*beat:
                r1,r2=row(prev),row(n)
                # Never erase a planned breath or role handoff.
                if r1.get('phrase')==r2.get('phrase') and r1['roles'].get(prev.program)==r2['roles'].get(n.program):
                    kept[-1]=replace(prev,duration=n.end-prev.start)
                    continue
            kept.append(n)
        out.extend(kept)
    return tuple(sorted(out,key=lambda n:(n.start,n.program,n.pitch)))

def melody_metrics(notes,trace,bpm):
    """Measure the foreground's actual exported timing, excluding drums and
    accompaniment. These are diagnostic quantities, not a listening score."""
    beat=60/bpm;span=4*beat
    lead=[]
    for n in notes:
        if n.program==128 or n.locked:continue
        i=min(len(trace)-1,max(0,int((n.start+1e-7)/span)))
        if trace[i].get('roles',{}).get(n.program)=='lead':lead.append(n)
    if not lead:return {}
    values=sorted(n.duration/beat for n in lead)
    pairs=[(a,b) for a,b in zip(lead,lead[1:]) if a.program==b.program]
    gaps=[max(0,b.start-a.end)/beat for a,b in pairs]
    return dict(notes=len(lead),median_beats=round(values[len(values)//2],3),
        short_fraction=round(sum(x<.5 for x in values)/len(values),3),
        held_fraction=round(sum(x>=1.25 for x in values)/len(values),3),
        median_gap_beats=round(sorted(gaps)[len(gaps)//2],3) if gaps else None)
