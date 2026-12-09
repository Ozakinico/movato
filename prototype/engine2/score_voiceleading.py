"""Phrase-wide accompaniment voicing search, including the actual foreground.

This is a bounded tonal voice-leading heuristic, not complete species counterpoint.
It keeps all three chord tones present and accompaniment below the melody.
"""
from score_core import sounding

def parallel(a,b,c,d):
    return (b-a)%12 in (0,7) and (d-c)%12==(b-a)%12 and (c-a)*(d-b)>0

def candidates(span,foreground,root_required):
    ch=span.chord
    active=[n.pitch for n,end,_ in foreground if n.start<span.end and end>span.start]
    top=min(active,default=75)-1
    out=[]
    for b in range(35,53):
        if b%12 not in (ch.pitches[:1] if root_required else ch.pitches):continue
        remaining=set(ch.pitches)-{b%12}
        for low in range(max(b+3,45),min(top-2,62)+1):
            if low%12 not in remaining:continue
            for high in range(low+3,min(top,69,low+12)+1):
                if high%12 not in remaining or high%12==low%12:continue
                cost=.08*abs(b-43)+.10*abs(low-53)+.10*abs(high-60)
                cost+=.30 if b%12!=ch.pitches[0] else 0.
                cost+=sum(.12 for q in active if q-high<=2)
                out.append((cost,(b,low,high)))
    if not out:raise RuntimeError('no ordered voicing below foreground')
    return sorted(out)[:36]

def choose_voice_path(spans,melody,key,cadence_bars,meter):
    fg=tuple(sounding(melody));states=[(0.,())]
    for i,span in enumerate(spans):
        required=i==0 or span.start//meter.ticks in cadence_bars or (
            i+1<len(spans) and spans[i+1].start//meter.ticks in cadence_bars and span.chord.degree==5)
        opts=candidates(span,fg,required)
        next_states={}
        first=next((n.pitch for n,end,_ in fg if n.start<=span.start<end),None)
        prev_fg=next((n.pitch for n,end,_ in fg if i and n.start<=spans[i-1].start<end),None)
        for score,path in states:
            for local,v in opts:
                cost=local
                if path:
                    old=path[-1]
                    cost+=.19*abs(v[0]-old[0])+.38*abs(v[1]-old[1])+.38*abs(v[2]-old[2])
                    for a,b in ((0,1),(0,2),(1,2)):
                        if parallel(old[a],old[b],v[a],v[b]):cost+=2.1
                    if first is not None and prev_fg is not None:
                        cost+=sum(1.6 for a,b in zip(old,v) if parallel(a,prev_fg,b,first))
                    # Dominant leading tone resolution in the same voice.
                    if spans[i-1].chord.degree==5 and span.chord.degree==1:
                        for a,b in zip(old,v):
                            if a%12==(key.tonic-1)%12 and b-a!=1:cost+=2.1
                    cost+=.8*sum(v[j]>old[j+1] or old[j]>v[j+1] for j in (0,1))
                item=(score+cost,path+(v,))
                if v not in next_states or item[0]<next_states[v][0]:next_states[v]=item
        states=sorted(next_states.values())[:24]
    return min(states)[1]
