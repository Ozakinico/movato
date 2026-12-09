"""One continuous score, with optional neural melodic proposals.
Harmony, bass, accompaniment and the phrase clock never change generator.
The model is a source of melodic ideas, not an alternate backing track.
All units within compose are beats until note emission.
"""
from dataclasses import replace
import math,random
from events import Event
from orchestration import RANGES

SCALES={'major':(0,2,4,5,7,9,11),'minor':(0,2,3,5,7,8,10)}

class Composer:
    def __init__(self,seed,programs,bpm):
        self.rng=random.Random(seed)
        self.harmony_rng=random.Random(seed ^ 0x6A09E667)
        self.programs=tuple(programs)
        self.tonic=self.rng.randrange(12)
        self.mode=self.rng.choice(('major','minor'))
        self.scale=tuple((self.tonic+p)%12 for p in SCALES[self.mode])
        self.degree=None
        self.roots=[]
        self.voicing=()
        self.bass=None
        self.lead=None
        self.bar=0
        self.motif=()
        self.used_model=False
        self.last_harmony=()
        self.previous_rhythm=None
        self.tempo=bpm
    def tonal(self):return self.tonic,self.mode
    def chord(self,degree):
        return tuple(self.scale[(degree+i)%7] for i in (0,2,4))
    def choose(self,items,temp=.45,rng=None):
        ordered=sorted(items,key=lambda x:x[0],reverse=True)[:5]
        best=ordered[0][0]
        return (rng or self.rng).choices([x[1] for x in ordered],
            [math.exp((x[0]-best)/temp) for x in ordered])[0]
    def harmony(self,v,first):
        if self.degree is None: degree=0
        else:
            prev=self.degree
            pcs=set(self.chord(prev))
            scores=[]
            for i in range(7):
                score=.27*len(pcs&set(self.chord(i)))
                score+=.6 if (i-prev)%7 in (3,4) else 0.
                score-=.5 if i==prev else 0.
                score-=.22*self.roots[-4:].count(i)
                if self.bar%4==3 and not first:score+=.9 if i in (0,4) else -.15
                if i==6:score-=.75*(1-v.tension)
                if self.bar%4==0 and first:score+=.4 if i==0 else 0.
                scores.append((score,i))
            degree=self.choose(scores,rng=self.harmony_rng)
        self.degree=degree;self.roots=(self.roots+[degree])[-8:]
        return self.chord(degree)
    def range(self,p,default):
        return RANGES.get(p,default)
    def nearest(self,pcs,lo,hi,target):
        return min((p for p in range(lo,hi+1) if p%12 in pcs),
            key=lambda p:(abs(p-target),p))
    def voice(self,chord):
        lo,hi=self.range(self.programs[2],(48,78))
        options=[]
        # Open upper-register dyads, leaving bass and lead distinct.
        for low in range(max(50,lo),min(hi-4,68)+1):
            if low%12 not in chord[1:]:continue
            for high in range(low+4,min(hi,low+12)+1):
                if high%12 not in chord or high%12==low%12:continue
                old=self.voicing or (56,64)
                score=-.22*(abs(low-old[0])+abs(high-old[1]))-.08*abs(high-64)
                if high%12==chord[0]:score+=.1
                options.append((score,(low,high)))
        if options:
            self.voicing=self.choose(options,.25,rng=self.harmony_rng)
        else:
            self.voicing=tuple(sorted({self.nearest((p,),lo,hi,60) for p in chord[1:]}))
        return self.voicing
    def rhythm(self,v):
        # Phrase-level rhythmic grammar, rather than independent random tracks.
        # Density is notes per unit time as well as per beat.
        activity=.55*v.density+.30*v.energy+.15*v.articulation
        activity*=min(1.25,max(.6,115/v.bpm))
        if activity<.30:
            candidates=[(0.,2.),(.5,2.5),(0.,1.5,3.),(1.,2.5)]
        elif activity<.58:
            candidates=[(0.,1.,2.5),(0.,.5,1.5,3.),(.5,1.5,2.,3.),(0.,1.5,2.,3.5)]
        else:
            candidates=[(0.,.5,1.,1.5,2.5,3.),(0.,.5,1.5,2.,3.,3.5),(.0,.75,1.5,2.,2.5,3.25),(0.,.5,1.,2.,2.5,3.,3.5)]
        if self.bar%4==3:
            candidates=[tuple(x for x in r if x<3.)+(3.,) for r in candidates]
        choices=[r for r in candidates if r!=self.previous_rhythm] or candidates
        r=self.rng.choice(choices);self.previous_rhythm=r
        return r
    def proposal(self,notes,start,end,v):
        lead=self.programs[0]
        beat=60/v.bpm
        candidates=sorted((n for n in notes if n.program==lead and start<=n.start/beat<end),
                          key=lambda n:(n.start,-n.duration,-n.pitch))
        grid=.25 if v.density>.68 and v.bpm<145 else .5
        unique={}
        for n in candidates:
            t=round((n.start/beat-start)/grid)*grid
            if not 0<=t<4:continue
            if t not in unique:unique[t]=n
        limit=7 if v.density>.60 and v.bpm<145 else 4 if v.density<.35 else 5
        seq=sorted(unique.items())
        if len(seq)<2 or len({n.pitch for _,n in seq})<2:return ()
        if len(seq)>limit:
            seq=[seq[round(i*(len(seq)-1)/(limit-1))] for i in range(limit)]
        # Carry the proposed interval contour instead of the model's stale key.
        first=seq[0][1].pitch
        return tuple((t,n.pitch-first) for t,n in seq)
    def compose(self,intent,bars,proposal=()):
        v=intent;beat=60/v.bpm
        self.used_model=False;self.last_harmony=()
        out=[]
        lead,bass,comp=self.programs[:3]
        def add(program,pitch,t,d,vel):
            d=min(d,bars*4-t)
            if d>1e-6:out.append(Event(t*beat,d*beat,int(pitch),program,max(1,min(127,round(vel)))))
        for index in range(bars):
            offset=index*4
            first=self.harmony(v,True)
            # Calm bars can breathe on one harmony. Other bars share a two-beat change.
            second=self.harmony(v,False) if v.energy>.44 or self.bar%2==1 else first
            chords=(first,second)
            self.last_harmony+=chords
            # Bass: anchor harmonic change, use a fifth only when space remains.
            lo,hi=self.range(bass,(32,55));hi=min(hi,58)
            for half,ch in enumerate(chords):
                t=offset+2*half
                p=self.nearest((ch[0],),lo,hi,self.bass if self.bass is not None else 43)
                self.bass=p
                add(bass,p,t,1.72 if v.energy<.55 else .82,61+18*v.energy)
                if v.energy>.55:
                    q=self.nearest((ch[2],),lo,hi,p)
                    add(bass,q,t+1,.72,46+17*v.energy)
                voicing=self.voice(ch)
                if v.flow>.62 and v.energy<.6:
                    # Quiet separated dyad, never a full-volume four-beat drone.
                    for k,n in enumerate(voicing):add(comp,n,t+.12*k,1.48-.12*k,30+14*v.energy)
                else:
                    for k,n in enumerate(voicing):
                        add(comp,n,t+.5+.5*k,.38+.38*v.flow,32+14*v.energy)
            idea=self.proposal(proposal,offset,offset+4,v)
            use=bool(idea)
            self.used_model|=use
            # Once per phrase group return the subject as a recognizable variation.
            recall=not use and self.motif and self.bar%4==2
            rhythm=tuple(t for t,_ in idea) if use else tuple(t for t,_ in self.motif) if recall else self.rhythm(v)
            contour=dict(idea if use else self.motif if recall else ())
            lo,hi=self.range(lead,(55,88))
            lo=min(hi-5,max(lo,61))
            center=max(lo+3,min(hi-3,60+18*v.register))
            anchor=self.lead if self.lead is not None else center
            notes=[]
            for i,t in enumerate(rhythm):
                ch=chords[min(1,int(t//2))]
                strong=abs(t-round(t))<1e-8 or i==len(rhythm)-1
                prev=self.lead if self.lead is not None else center
                target=anchor+contour[t] if t in contour else center+3*math.sin((self.bar%4*4+t)/16*math.pi*2)
                # Model contour is an idea; use chord tones at structural attacks,
                # diatonic passing tones between them, with bounded leaps.
                pcs=ch if strong else self.scale
                options=[p for p in range(lo,hi+1) if p%12 in pcs and abs(p-prev)<=9]
                if not options:options=[p for p in range(lo,hi+1) if p%12 in pcs]
                scores=[]
                for p in options:
                    score=-.30*abs(p-target)-.19*abs(p-prev)-.075*abs(p-center)
                    if p==prev:score-=.75
                    if p%12 in ch:score+=.30
                    # Avoid close collisions with a sounding accompaniment.
                    for n in out:
                        if n.program==comp and n.start<=(offset+t)*beat<n.end:
                            if abs(p-n.pitch)<=2:score-=1.7
                    if self.bar%4==3 and i==len(rhythm)-1 and p%12==ch[0]:score+=.9
                    scores.append((score,p))
                p=self.choose(scores,.22 if use else .50)
                nxt=rhythm[i+1] if i+1<len(rhythm) else 4.
                # No note crosses a harmonic change unless its pitch is common.
                cap=nxt-t
                if t<2 and p%12 not in second:cap=min(cap,2-t)
                duration=cap*(.51+.40*v.flow)*(1-.22*v.articulation)
                add(lead,p,offset+t,max(.04,duration),72+18*v.energy+(6 if strong else 0))
                notes.append((t,p));self.lead=p
            if notes and (not self.motif or self.bar%8==0 or use):
                self.motif=tuple((t,p-notes[0][1]) for t,p in notes)
            # Optional color instruments answer in actual gaps only.
            if len(self.programs)>3 and v.energy>.63 and notes and rhythm[-1]<3.:
                color=self.programs[3+self.bar%(len(self.programs)-3)]
                low,high=self.range(color,(58,83))
                p=self.nearest((second[1],second[2]),low,high,self.lead+4)
                add(color,p,offset+3.25,.48,37+14*v.energy)
            self.bar+=1
        return tuple(sorted(out,key=lambda n:(n.start,n.program,n.pitch)))
