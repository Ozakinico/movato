"""Adaptive score engine: shared phrase/harmony plan, memorable subjects,
dynamic musical roles, coordinated rhythm and optional neural proposals.
The old coherent composer remains a reproducible comparison baseline.
"""
from dataclasses import dataclass,replace
from collections import defaultdict
import math,random
from events import Event
from orchestration import RANGES
from playing import family
from score_plan import Form,Harmony,Palette,clamp
from lyric import singing,shape_cell,melodic_line

@dataclass(frozen=True)
class Cell:
    time: float
    interval: int
    length: float

def fits(p,lo,hi):return lo<=p<=hi

def nearest(pcs,lo,hi,target):
    options=[p for p in range(lo,hi+1) if p%12 in pcs]
    return min(options,key=lambda p:(abs(p-target),p)) if options else round(max(lo,min(hi,target)))

def range_for(program,role):
    ranges={'lead':(55,91),'bass':(31,58),'inner':(48,76),'counter':(55,88),'pulse':(48,81),'color':(60,96)}
    lo,hi=RANGES.get(program,ranges[role])
    a,b=ranges[role]
    return (max(lo,a),min(hi,b)) if min(hi,b)-max(lo,a)>=12 else (lo,hi)

def model_cell(notes,program,beat,offset=0):
    # Real decoded note rhythm and relative pitch contour; no literal tune copy.
    unique={}
    for n in sorted(notes,key=lambda n:(n.start,-n.velocity,-n.pitch)):
        if n.program!=program or n.locked:continue
        t=round((n.start/beat-offset)*4)/4
        if 0<=t<4 and t not in unique:unique[t]=n
    seq=sorted(unique.items())
    if len(seq)<3 or len({n.pitch for _,n in seq})<2:return ()
    if len(seq)>6:seq=[seq[round(i*(len(seq)-1)/5)] for i in range(6)]
    first=seq[0][1].pitch
    return tuple(Cell(t,max(-12,min(12,n.pitch-first)),min(1.8,max(.25,n.duration/beat))) for t,n in seq)

class AdaptiveComposer:
    def __init__(self,seed,programs,bpm,*,lyrical=True):
        self.lyrical=lyrical
        self.phrase_anchor=None
        if len(programs)<3 or len(set(programs))!=len(programs):raise ValueError('need distinct ensemble programs')
        self.programs=tuple(programs)
        self.rng=random.Random(seed)
        self.texture_rng=random.Random(seed^0xC8FA13)
        tonic=self.rng.randrange(12);mode=self.rng.choice(('major','minor'))
        self.harmony=Harmony(seed^0x5F35,tonic,mode)
        self.form=Form(seed^0x9173)
        self.motifs={}
        self.answers={}
        self.previous={}
        self.roles={}
        self.bar=0
        self.last_harmony=()
        self.last_trace=[]
        self.used_model=False
        self.lead_program=self.programs[0]
    def tonal(self):return self.harmony.tonic,self.harmony.mode
    def rhythm_cell(self,p):
        # Generate a recognizable 3–6 attack cell with rests and unequal lengths.
        count=max(3,min(6,round(3+3*p.density)))
        start=self.rng.choice((0.,.5,0.,.25))
        ts=[start]
        while len(ts)<count:
            remaining=count-len(ts)
            options=[x for x in (.5,.75,1.,1.5) if ts[-1]+x<=3.75-(remaining-1)*.5]
            if not options:break
            weights=[(1.4 if x in (.75,1.) else 1.)*(1.3 if (p.drive>.6 and x<=.75) else 1.) for x in options]
            ts.append(ts[-1]+self.rng.choices(options,weights)[0])
        contour=[0]
        direction=self.rng.choice((-1,1))
        for i in range(1,len(ts)):
            step=self.rng.choice((1,2,2,3,4,5))*direction
            if abs(contour[-1]+step)>9:step=-step
            contour.append(contour[-1]+step)
            if i>=len(ts)//2 or self.rng.random()<.22:direction=-direction
        return tuple(Cell(t,q,min(1.8,(ts[i+1] if i+1<len(ts) else 4)-t)) for i,(t,q) in enumerate(zip(ts,contour)))
    def answer(self,cell,p):
        # Related but not identical rhythm and contour. Keep the opening
        # interval identity while changing the later trajectory and landing.
        opening=cell[0].time
        result=[]
        for i,c in enumerate(cell):
            t=round((opening+(c.time-opening)*.86+(0 if i==0 else .25))*4)/4
            if t>=3.75:continue
            q=c.interval if i<2 else round(-.65*c.interval+2)
            result.append(Cell(t,q,c.length*(1.15 if i==len(cell)-1 else .85)))
        result=tuple(sorted({c.time:c for c in result}.values(),key=lambda c:c.time))
        return result if len(result)>=2 else cell

    def express_cell(self,cell,p,position,length):
        # Adjust actual attacks on every bar; do not redefine the stored subject.
        # In sparse phrases retain the identifying first two attacks and a landing.
        cell=list(cell)
        if p.density<.32 and len(cell)>3:
            cell=[cell[0],cell[1],cell[-1]]
        elif p.density>.68 and p.drive>.55 and len(cell)<7:
            gaps=[(b.time-a.time,i) for i,(a,b) in enumerate(zip(cell,cell[1:])) if b.time-a.time>=.75]
            if gaps:
                _,i=max(gaps)
                a,b=cell[i:i+2];t=round((a.time+b.time)*2)/4
                if a.time<t<b.time:
                    cell.insert(i+1,Cell(t,round((a.interval+b.interval)/2),.45))
        if position==length-1 and len(cell)>=3 and p.flow>.58:
            # An audible phrase end may leave a rest rather than cram a new attack.
            last=cell[-1]
            if last.time>3.25:cell[-1]=replace(last,time=3.25,length=.6)
        return tuple(sorted({c.time:c for c in cell}.values(),key=lambda c:c.time))

    def vary(self,cell,kind,position,p):
        if position==0 and kind in ('statement','return'):return cell
        if kind=='fragment':
            cell=cell[:max(2,len(cell)-1)]
        if kind=='invert':return tuple(replace(c,interval=-c.interval) for c in cell)
        if kind=='augment':
            return tuple(replace(c,time=round(c.time*1.25*4)/4,length=c.length*1.25) for c in cell if c.time*1.25<3.9)
        if kind=='answer' or position%3==1:
            return tuple(replace(c,interval=c.interval if i<len(cell)-2 else -c.interval+2) for i,c in enumerate(cell))
        if kind=='extend':
            return tuple(replace(c,interval=c.interval+(2 if i==len(cell)-1 else 0)) for i,c in enumerate(cell))
        if kind=='sequence':return tuple(replace(c,interval=c.interval+2) for c in cell)
        return cell
    def select_roles(self,plan,p,position):
        primary,bass,inner=self.programs[:3]
        colors=list(self.programs[3:])
        melodic=[x for x in colors if family(x) not in ('mallets','harp','bass','pad')]
        if position==0 or not self.roles:
            lead=primary
            if melodic and (plan.state in ('contrast','return') or (plan.state=='expand' and self.texture_rng.random()<.6)):
                # Handoff is stable through the phrase; rest of ensemble adjusts.
                lead=self.texture_rng.choice([x for x in melodic if x!=self.lead_program] or melodic)
            self.lead_program=lead
            available=[x for x in (primary,*colors) if x!=lead]
            roles={lead:'lead',bass:'bass',inner:'inner'}
            count=min(len(available),round(len(available)*(.12+.70*p.depth+.18*p.width)))
            if plan.state=='contrast':count=min(count,1)
            if plan.state=='expand':count=max(count,min(len(available),3))
            # Choose a playable independent counterline and colors; no universal doubling.
            if count and available:
                counter=[x for x in available if family(x) not in ('mallets','harp','bass','pad')]
                if p.depth>.40 and counter:
                    x=self.texture_rng.choice(counter);roles[x]='counter';available.remove(x);count-=1
                if count and available:
                    x=min(available,key=lambda x:family(x) not in ('harp','keys','mallets','guitar'))
                    roles[x]='pulse' if p.drive>.48 else 'color';available.remove(x);count-=1
                if count and available and plan.state=='expand' and p.width>.67:
                    x=self.texture_rng.choice(available);roles[x]='double';available.remove(x);count-=1
                while count and available:
                    x=available.pop(self.texture_rng.randrange(len(available)));roles[x]='support';count-=1
            self.roles=roles
        return dict(self.roles)
    def compose(self,intent,bars,proposal=(),*,palette=None,ending=False):
        if bars<1:raise ValueError('positive bars required')
        p=palette or Palette.from_intent(intent)
        beat=60/intent.bpm
        self.used_model=False;self.last_harmony=();self.last_trace=[]
        out=[]
        for index in range(bars):
            offset=index*4
            plan,pos=self.form.next(p)
            finish=ending and index==bars-1
            roles=self.select_roles(plan,p,pos)
            lead=next(k for k,v in roles.items() if v=='lead')
            bass=self.programs[1];inner=self.programs[2]
            local=[]
            def put(program,pitch,t,length,velocity):
                length=min(length,4-t)
                if length<=0 or not 0<=t<4:return
                n=Event((offset+t)*beat,length*beat,int(pitch),program,round(max(1,min(127,velocity))))
                if any(x.program==program and x.pitch==n.pitch and min(x.end,n.end)>max(x.start,n.start)+1e-8 for x in local):return
                local.append(n)
            # Plan harmony before generating voices. The model can softly suggest
            # pitch classes in the accompaniment, but the selected function resolves.
            hints=tuple(n.pitch%12 for n in proposal if n.program in self.programs[1:3] and offset<=n.start/beat<offset+4)
            first=self.harmony.choose(p,plan,pos,0,hints=hints)
            second=self.harmony.choose(p,plan,pos,1,ending=finish,hints=hints) if (finish or p.drive>.40 or first.resolution is not None or pos==plan.length-1) else first
            chords=(first,second)
            self.last_harmony+=tuple(ch.pcs for ch in chords)
            def chord_at(t):return chords[0 if t<2 else 1]
            # The motif bank never overwrites A on every model arrival.
            idea=model_cell(proposal,self.programs[0],beat,offset)
            motif_id=plan.motif
            if motif_id not in self.motifs:
                self.motifs[motif_id]=idea or self.rhythm_cell(p)
                if idea:self.used_model=True
            if motif_id not in self.answers:
                self.answers[motif_id]=self.answer(self.motifs[motif_id],p)
            source=self.answers[motif_id] if pos%2==1 else self.motifs[motif_id]
            cell=self.vary(source,plan.variation,pos,p)
            # Neural proposals can supply an answer at a phrase interior, not replace the whole subject.
            if idea and pos>0 and pos%2==1 and plan.variation!='return':
                cell=idea;self.used_model=True
            if not cell:cell=self.motifs[motif_id]
            cell=self.express_cell(cell,p,pos,plan.length)
            cell=tuple(sorted({c.time:c for c in cell if c.time<4}.values(),key=lambda c:c.time))
            if self.lyrical:cell=shape_cell(cell,p,pos,plan.length)
            if finish:cell=(Cell(0,0,1.),Cell(2,0,2.))
            lo,hi=range_for(lead,'lead')
            center=lo+(hi-lo)*(.37+.26*p.register+.13*p.width)
            anchor=self.previous.get('lead',round(center))
            anchor=nearest(first.pcs,lo,hi,center*.6+anchor*.4)
            if self.lyrical:
                if pos==0 or self.phrase_anchor is None:self.phrase_anchor=anchor
                anchor=nearest(first.pcs,lo,hi,self.phrase_anchor)
            melodic=[]
            # Write the lead, respecting harmonic boundaries and phrase-level dynamics.
            arc=math.sin(math.pi*(pos+.5)/plan.length)
            model_roles=['lead'] if idea and (self.used_model or (pos>0 and pos%2==1 and plan.variation!='return')) else []
            line=melodic_line(cell,p,plan,pos,chords,self.harmony.scale,self.harmony.tonic,lo,hi,
                self.previous.get('lead',anchor),anchor,center,finish) if self.lyrical else None
            for i,c in enumerate(cell):
                ch=chord_at(c.time)
                prev=self.previous.get('lead',anchor)
                target=anchor+c.interval+ (3*arc*p.width if plan.state in ('build','expand') else 0)
                strong=c.time%1==0 or i==len(cell)-1
                pcs=ch.pcs if strong else tuple(set(self.harmony.scale)|set(ch.pcs))
                if finish and i==len(cell)-1:pcs=(self.harmony.tonic,)
                candidates=[n for n in range(lo,hi+1) if n%12 in pcs]
                pitch=min(candidates,key=lambda n:(.75*abs(n-target)+.32*abs(n-prev)+.16*abs(n-center)+max(0,abs(n-prev)-7)*1.5+(1.2 if n==prev and not finish else 0),n))
                following=cell[i+1].time if i+1<len(cell) else 4.
                maxlen=following-c.time
                if c.time<2 and pitch%12 not in second.pcs:maxlen=min(maxlen,2-c.time)
                dur=min(maxlen,c.length*(.85+.35*p.flow))*(.64+.34*p.flow)*(1-.20*p.articulation)
                if finish and i==len(cell)-1:dur=1.9
                if line is not None:pitch,dur=line[i]
                vel=49+39*p.energy+12*arc+ (7 if strong else 0)
                if self.lyrical and singing(p):
                    # Sustain-oriented notes need sufficient attack amplitude;
                    # phrasing is carried by expression rather than detached accents.
                    vel=60+28*p.energy+9*arc+(3 if strong else 0)
                put(lead,pitch,c.time,max(.06,dur),vel)
                melodic.append((c.time,pitch,dur))
                self.previous['lead']=pitch
            # Shared harmonic voices: smooth inversions, space for the foreground.
            for half,ch in enumerate(chords):
                t=half*2
                lo,hi=range_for(bass,'bass')
                target=lo+(hi-lo)*(.60-.33*p.width)
                root=nearest((ch.bass,),lo,hi,.58*self.previous.get('bass',target)+.42*target)
                self.previous['bass']=root
                if plan.texture=='pulse' and p.drive>.68:
                    put(bass,root,t,.70,51+29*p.energy)
                    q=nearest((ch.pcs[2],),lo,hi,root)
                    put(bass,q,t+1,.67,44+22*p.energy)
                else:
                    put(bass,root,t,1.98 if self.lyrical and singing(p) else 1.82,45+28*p.energy)
                # Two inner voices; optional upper chord color on high depth.
                lo,hi=range_for(inner,'inner')
                active=[q for a,q,d in melodic if a<t+2 and a+d>t]
                old=self.previous.get('inner',(lo+5,lo+12))
                pairs=[]
                for a in range(lo,hi+1):
                    if a%12 not in ch.pcs:continue
                    for b in range(a+4,min(hi,a+14)+1):
                        if b%12 not in ch.pcs or a%12==b%12:continue
                        covered=len(set((root%12,a%12,b%12))&set(ch.pcs))
                        score=abs(a-old[0])*.25+abs(b-old[1])*.25+abs((a+b)/2-(lo+hi)/2)*.10-2*covered
                        score+=sum(2.4 for q in active for n in (a,b) if abs(q-n)<=2)
                        pairs.append((score,(a,b)))
                pair=min(pairs)[1] if pairs else (nearest(ch.pcs,lo,hi,lo+5),)
                self.previous['inner']=(pair[0],pair[-1])
                for j,n in enumerate(pair):
                    if plan.texture=='sustain' or (self.lyrical and singing(p)):
                        put(inner,n,t,1.98 if self.lyrical and singing(p) else 1.86,27+22*p.depth+10*p.energy)
                    elif plan.texture=='pulse':
                        put(inner,n,t+.5*j,.68,31+18*p.energy)
                        put(inner,n,t+1.25+.25*j,.43,26+18*p.energy)
                    else:
                        put(inner,n,t+.5*j,1.05,28+18*p.energy)
            # Generate independent secondary voices from the shared score.
            for program,role in roles.items():
                if role in ('lead','bass','inner'):continue
                lo,hi=range_for(program,'counter' if role=='counter' else 'pulse' if role=='pulse' else 'color')
                if role=='double':
                    # Intentional octave doubling only in an expanded phrase.
                    for t,q,d in melodic:
                        opts=[q+s for s in (-12,12) if fits(q+s,lo,hi)]
                        if opts:put(program,max(opts),t,d,35+18*p.energy)
                    continue
                if role=='counter':
                    neural=model_cell(proposal,program,beat,offset)
                    times=[c.time for c in neural] if neural else ([.75,2.75] if pos%2==0 else [1.5,3.25])
                    if neural:self.used_model=True;model_roles.append('counter')
                elif role=='pulse':
                    times=[i*.5 for i in range(8)] if p.drive>.70 else [.5,1.5,2.5,3.5]
                elif role=='support':times=[0.,2.]
                else:times=[1.75,3.5] if p.flow>.5 else [.75,3.]
                previous=self.previous.get(program,lo+(hi-lo)*.65)
                for i,t in enumerate(times):
                    ch=chord_at(t)
                    # Counterlines and colors avoid simultaneous foreground accents,
                    # use stable chord tones, prefer contrary motion when possible.
                    onsets=[q for a,q,d in melodic if abs(a-t)<.16]
                    if onsets and role in ('counter','color'):continue
                    sounding=[q for a,q,d in melodic if a<=t<a+d]
                    target=previous
                    if role=='counter' and len(melodic)>1:target-=.50*(melodic[-1][1]-melodic[0][1])
                    if role=='counter' and neural:target+=neural[min(i,len(neural)-1)].interval*.35
                    if role=='pulse':target=lo+(hi-lo)*(.3+.12*(i%3))
                    pcs=ch.pcs
                    active_notes=[n for n in local if n.start<=(offset+t)*beat<n.end]
                    choices=[q for q in range(lo,hi+1) if q%12 in pcs and not any(abs(q-n)<=2 for n in sounding)
                             and not any(abs(q-n.pitch)<=2 and min(q,n.pitch)<65 for n in active_notes)]
                    if not choices:continue
                    if len(active_notes)>=max(3,round(3+4*p.depth)):continue
                    q=min(choices,key=lambda q:(abs(q-target)+(.6 if q==previous else 0)+sum(.7 for n in active_notes if q%12==n.pitch%12),q))
                    length={'counter':.84+.58*p.flow,'pulse':.30+.17*p.flow,'color':.44,'support':1.78}[role]
                    if self.lyrical and singing(p) and role in ('counter','support'):
                        length=1.65 if role=='counter' else 1.98
                    if i+1<len(times):length=min(length,times[i+1]-t)
                    length=min(length,(2 if t<2 else 4)-t)
                    put(program,q,t,length,{'counter':44,'pulse':31,'color':33,'support':29}[role]+20*p.energy)
                    previous=q
                self.previous[program]=previous
            out.extend(local)
            self.last_trace.append(dict(bar=self.bar+1,section=plan.state,phrase=self.form.index,position=pos,
                 phrase_length=plan.length,motif=motif_id,variation=plan.variation,texture=plan.texture,
                 roles=roles,chords=[ch.label for ch in chords],chord_pcs=[ch.pcs for ch in chords],
                 bass_pcs=[ch.bass for ch in chords],ending=finish,model_material=bool(model_roles),model_roles=model_roles,
                 harmony_hint_pcs=sorted(set(hints)),palette=vars(p)))
            self.bar+=1
        return tuple(sorted(out,key=lambda n:(n.start,n.program,n.pitch)))

def adaptive_drums(phrase,trace,ensemble):
    """Support the same pulse without a universal kick/snare backbeat.
    A quiet bar may intentionally contain no percussion."""
    beat=60/phrase.intent.bpm
    out=[]
    acoustic=ensemble in ('chamber','orchestral','cinematic')
    for i,row in enumerate(trace):
        p=row['palette'];e=p['energy'];drive=p['drive']
        base=i*4
        def add(t,pitch,vel,d=.16):
            start=(base+t)*beat
            length=min(d*beat,phrase.seconds-start)
            if length>0:out.append(Event(start,length,pitch,128,round(max(1,min(127,vel)))))
        if e<.30 and drive<.42:continue
        if acoustic:
            add(0,41,38+43*e,.30)
            if drive>.5:add(2,45,36+38*e,.23)
            if row['section'] in ('build','expand') and drive>.57:
                for t in (1.5,2.5,3.5):add(t,38,24+32*e)
            if row['section']=='expand' and row['position']==0:add(0,49,43+30*e,.8)
        else:
            add(0,36,45+40*e)
            if drive>.42:add(2,36,38+33*e)
            if drive>.51:
                for t in (1,3):add(t,38,37+31*e)
            if drive>.65:
                for t in (.5,1.5,2.5,3.5):add(t,42,22+24*e)
        if row['position']==row['phrase_length']-1 and drive>.62 and not row['ending']:
            add(3.75,47,35+30*e)
    return tuple(out)
