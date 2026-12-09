"""Select a compact, coherent melodic fragment rather than first arbitrary notes."""
from statistics import median

def choose_fragment(group,beat):
    seq=sorted(group,key=lambda n:(n.start,n.pitch))
    candidates=[]
    for i in range(len(seq)):
        for size in range(3,7):
            part=seq[i:i+size]
            if len(part)!=size or len({n.pitch for n in part})<3: continue
            intervals=[b.pitch-a.pitch for a,b in zip(part,part[1:])]
            gaps=[(b.start-a.start)/beat for a,b in zip(part,part[1:])]
            if min(gaps)<=0 or max(gaps)>2.5: continue
            span=max(n.pitch for n in part)-min(n.pitch for n in part)
            if span>24: continue
            score=1.2*sum(1<=abs(x)<=5 for x in intervals)/len(intervals)
            score-=.65*sum(abs(x)>9 for x in intervals)/len(intervals)
            score+=.25*min(1.,span/7)+.12*size
            score+=.25*max(0.,min(1.,part[-1].duration/beat))
            score+=.25*sum(n.locked for n in part)/size
            score-=.15*max(0.,max(gaps)-median(gaps))
            candidates.append((score,-i,part))
    return max(candidates,key=lambda x:(x[0],x[1]))[2] if candidates else []
