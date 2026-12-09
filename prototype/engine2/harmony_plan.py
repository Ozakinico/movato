"""Small optional harmonic horizon. Suggestions, not a fixed progression.
Score transitions in a local key, recent harmony, motif anchors and expression.
Return no plan if key is uncertain. No new neural inference."""
import math

def plan_harmony(key,history,theme,intent,seconds,programs):
    if key is None or seconds<=0: return ()
    root,mode=key
    scale=(0,2,4,5,7,9,11) if mode=="major" else (0,2,3,5,7,8,10)
    chords=[tuple((root+scale[(i+j)%7])%12 for j in (0,2,4)) for i in range(7)]
    hist=[n for n in history if n.program!=128]
    end=max((n.end for n in hist),default=0.)
    tail=[n for n in hist if n.end>=end-.5]
    previous={n.pitch%12 for n in tail}
    bass=[n for n in tail if n.program==programs[1]]
    last_bass=max(bass,key=lambda n:n.end).pitch%12 if bass else None
    beat=60/intent.bpm
    # Two-beat harmonic windows, up to eight for four bars. No fixed cadence at end.
    step=2*beat
    count=min(8,max(1,math.ceil(seconds/step-1e-9)))
    beams=[(0.,())]
    for i in range(count):
        t=i*step
        anchors=[n for n in theme if n.start<t+step and n.end>t]
        candidates=[]
        for score,seq in beams:
            prior=set(chords[seq[-1]]) if seq else previous
            for degree,chord in enumerate(chords):
                pcs=set(chord)
                value=.35*len(prior&pcs)
                if seq:
                    value+=.25 if (degree-seq[-1])%7 in (3,4) else 0.
                    value-=.40 if degree==seq[-1] and intent.density>.55 else 0.
                    value-=.45 if len(seq)>1 and degree==seq[-1]==seq[-2] else 0.
                elif last_bass is not None:
                    value+=.25 if chord[0]==last_bass else 0.
                value+=sum((.7 if n.start>=t and n.start-t<.12*beat else .25)
                           for n in anchors if n.pitch%12 in pcs)
                if degree==6: value+=.6*(intent.tension-.6)
                if degree==0: value+=.25*(1-intent.tension)
                if not seq and not prior and degree==0: value+=.25
                candidates.append((score+value,seq+(degree,)))
        beams=sorted(candidates,key=lambda x:(-x[0],x[1]))[:6]
    return tuple(chords[x] for x in beams[0][1])
