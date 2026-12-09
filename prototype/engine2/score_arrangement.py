"""Arrange an already composed score. Never change the foreground's pitch or
written timing. Roles follow phrase-level expression; texture is independent
of instrumentation. No reference-song arrangement or automatic song duration.
"""
from dataclasses import replace
import random,math
from score_core import Voice,Symbol,PPQ,rest_span,tied_note,sounding
from ensembles import select_programs
from orchestration import RANGES

def section_levels(bars,curve):
    # Explicit audition stimuli only. They are not compulsory song forms.
    curves={'steady':(.52,.52),'gentle':(.28,.42,.30),
            'expansive':(.30,.60,.38,.86,.42),'rhythmic':(.60,.76,.52,.78)}
    points=curves[curve];out=[]
    for i in range(bars):
        x=i/max(1,bars-1)*(len(points)-1);j=min(int(x),len(points)-2)
        out.append(points[j]+(points[j+1]-points[j])*(x-j))
    return tuple(out)

def merge_common(symbols):
    # Ties are explicit; do not merge attacks intended as a pulse or locked.
    out=list(symbols)
    for i in range(1,len(out)):
        a,b=out[i-1],out[i]
        if a.pitch is None or a.pitch!=b.pitch or a.end!=b.start or a.locked or b.locked:continue
        if a.articulation not in ('legato','tenuto') or b.articulation not in ('legato','tenuto'):continue
        if a.role not in ('inner','support') or b.role!=a.role:continue
        out[i-1]=replace(a,tie_out=True,intent='sustain')
        out[i]=replace(b,tie_in=True,intent='sustain')
    return tuple(out)

def arrange_score(score,report,seed,*,ensemble='compact',depth=.55,drive=.45,levels=None,full=False,stable_lead=False,custom_programs=None):
    if not 0<=depth<=1 or not 0<=drive<=1:raise ValueError('arrangement expression outside range')
    if len(score.voices)!=4:raise ValueError('expected tonal four-voice study')
    if any(s.locked for v in score.voices for s in v.symbols):
        # No implicit rearrangement of a locked human score.
        raise ValueError('locked input requires an explicit arrangement contract')
    rng=random.Random(seed);m=score.meter
    levels=tuple(levels) if levels is not None else (.5,)*score.bars
    if len(levels)!=score.bars or any(not 0<=x<=1 for x in levels):raise ValueError('invalid expression trajectory')
    melody,bass,low,high=score.voices
    harmony=report['harmony']
    fg=tuple(sounding(melody))
    phrases=[x['end_measure'] for x in report['phrases']]
    if not phrases or phrases[-1]!=score.bars:raise ValueError('incomplete phrase map')
    programs=select_programs(ensemble,custom=custom_programs) if full else (0,0,0)
    startbar=0;sections=[]
    for i,endbar in enumerate(phrases):
        intensity=sum(levels[startbar:endbar])/(endbar-startbar)
        texture='pulse' if drive*.7+intensity*.3>.56 else 'sustain' if intensity<.43 else 'broken'
        sections.append(dict(start_measure=startbar+1,end_measure=endbar,energy=round(intensity,3),texture=texture))
        startbar=endbar
    def section(bar):return next(s for s in sections if s['start_measure']<=bar+1<=s['end_measure'])
    def energy(bar):return levels[bar]
    def playable(preferred,symbols):
        pitches=[s.pitch for s in symbols if s.pitch is not None]
        for p in (preferred,*programs,0):
            low,high=RANGES.get(p,(0,127))
            if all(low<=q<=high for q in pitches):return p
        return 0
    def write_segment(out,start,end,pitch,vel,art,role):
        if end<=start:return
        if pitch is None:out.extend(rest_span(start,end-start,m,role=role))
        else:out.extend(tied_note(start,end-start,pitch,m,velocity=vel,articulation=art,role=role))
    # Keep original melody as a single part for piano groove. In an ensemble
    # hand off only at complete phrase boundaries and only to playable programs.
    if full:
        leads={}
        primary=programs[0]
        previous=primary
        if stable_lead:
            pitches=[s.pitch for s in melody.symbols if s.pitch is not None]
            primary=next((p for p in (programs[0],*programs[3:],0) if all(RANGES.get(p,(0,127))[0]<=q<=RANGES.get(p,(0,127))[1] for q in pitches)),0)
        for i,row in enumerate(sections):
            a=(row['start_measure']-1)*m.ticks;b=row['end_measure']*m.ticks
            pitches=[s.pitch for s in melody.symbols if a<=s.start<b and s.pitch is not None]
            opts=[p for p in programs[3:] if pitches and all(RANGES.get(p,(48,96))[0]<=q<=RANGES.get(p,(48,96))[1] for q in pitches)
                  and p not in (9,46,11)]
            program=primary
            if not stable_lead and opts and i>0 and (row['energy']<.45 or i%2==1):program=rng.choice([p for p in opts if p!=previous] or opts)
            if pitches and not all(RANGES.get(program,(48,96))[0]<=q<=RANGES.get(program,(48,96))[1] for q in pitches):
                program=primary if all(RANGES.get(primary,(48,96))[0]<=q<=RANGES.get(primary,(48,96))[1] for q in pitches) else 0
            row['lead_program']=program;previous=program
        for program in sorted({r['lead_program'] for r in sections}):
            seq=[]
            for s in melody.symbols:
                row=section(s.start//m.ticks)
                if row['lead_program']==program:seq.append(s)
                else:seq.append(replace(s,pitch=None,tie_in=False,tie_out=False,role='rest',intent='ordinary'))
            leads[program]=Voice(f'lead {program}',program,tuple(seq))
        foreground=tuple(leads.values())
    else:foreground=(melody,)
    bass_out=[];inner_out=[[],[]];counter_out=[];pulse_out=[]
    counter_program=next((p for p in programs[3:] if p not in {s.get('lead_program') for s in sections} and p not in (9,46,11)),None) if full else None
    pulse_program=next((p for p in programs[3:] if p not in {s.get('lead_program') for s in sections} and p!=counter_program),None) if full else None
    old_counter=None
    for span in harmony:
        a,b=span['start'],span['end'];bar=a//m.ticks;row=section(bar);e=energy(bar)
        pcs=tuple(span['pitches'])
        bnote=next(s.pitch for s in bass.symbols if s.start<=a<s.end)
        lower=[next(s.pitch for s in v.symbols if s.start<=a<s.end) for v in (low,high)]
        # Shared harmonic pulse, not independent rhythms for every part.
        beats=list(range(a,b,PPQ));texture=row['texture']
        if texture=='pulse' and b-a>=2*PPQ:
            for j,t in enumerate(beats):
                end=min(b,t+PPQ)
                root=bnote if j%2==0 else min((q for q in range(35,53) if q%12==pcs[2]),key=lambda q:abs(q-bnote))
                write_segment(bass_out,t,end,root,round(53+20*e+(4 if j==0 else 0)),'normal','bass')
        else:write_segment(bass_out,a,b,bnote,round(52+18*e),'tenuto','bass')
        for j,pitch in enumerate(lower):
            dest=inner_out[j]
            if texture=='sustain' or b-a<2*PPQ:
                write_segment(dest,a,b,pitch,round(41+13*e),'legato','inner')
            elif texture=='broken':
                # Interlock the voices: one holds the harmony, the other
                # leaves space for the main melody and enters on beat 2/3.
                if j==0:write_segment(dest,a,b,pitch,round(42+13*e),'legato','inner')
                else:
                    split=a+PPQ
                    write_segment(dest,a,split,None,1,'normal','rest')
                    write_segment(dest,split,b,pitch,round(41+14*e),'tenuto','inner')
            else:
                for k,t in enumerate(beats):
                    end=min(b,t+PPQ)
                    sounding_now=k%2==j or k==0
                    write_segment(dest,t,end,pitch if sounding_now else None,round(43+14*e),'normal','inner' if sounding_now else 'rest')
        # Counterline participates only when there is space and a meaningful
        # secondary voice. It observes all overlapping foreground pitches.
        for t in beats:
            end=min(b,t+PPQ);active=[n.pitch for n,nend,_ in fg if n.start<end and nend>t]
            onset=any(n.start==t for n,_,_ in fg)
            counter=None
            if counter_program is not None and e*depth>.24 and (not onset or (t-a)//PPQ%2==1):
                lo,hi=RANGES.get(counter_program,(55,84));lo=max(54,lo);hi=min(83,hi)
                opts=[q for q in range(lo,hi+1) if q%12 in pcs and all(abs(q-p)>=3 for p in active)
                      and (not active or q<min(active))]
                if opts:
                    target=old_counter if old_counter is not None else 63
                    counter=min(opts,key=lambda q:abs(q-target)+.35*abs(q-63)+(1.3 if q==old_counter else 0))
                    old_counter=counter
            if counter_program is not None:
                write_segment(counter_out,t,end,counter,round(39+17*e),'tenuto','counter' if counter is not None else 'rest')
            # Optional color/pulse only at a selected subdivision, with
            # rest for the remainder. Never add a permanent extra melody.
            if pulse_program is not None:
                attack=e*depth>.35 and drive>.48 and (t-a)//PPQ%2==1
                lo,hi=RANGES.get(pulse_program,(60,90));lo=max(60,lo);hi=min(88,hi)
                opts=[q for q in range(lo,hi+1) if q%12 in pcs and all(abs(q-p)>=4 for p in active)]
                if attack and opts and end-t>=PPQ//2:
                    q=min(opts,key=lambda q:abs(q-76))
                    write_segment(pulse_out,t,t+PPQ//2,q,round(35+16*e),'normal','color')
                    if t+PPQ//2<end:write_segment(pulse_out,t+PPQ//2,end,None,1,'normal','rest')
                else:write_segment(pulse_out,t,end,None,1,'normal','rest')
    voices=foreground+(Voice('bass',playable(programs[1],bass_out),tuple(bass_out)),
        Voice('inner 1',playable(programs[2],inner_out[0]),merge_common(inner_out[0])),
        Voice('inner 2',playable(programs[2],inner_out[1]),merge_common(inner_out[1])))
    if counter_program is not None:voices+=(Voice('counter',counter_program,tuple(counter_out)),)
    if pulse_program is not None:voices+=(Voice('color pulse',pulse_program,tuple(pulse_out)),)
    return replace(score,voices=voices),sections
