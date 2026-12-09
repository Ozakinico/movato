"""Score-level rhythmic interaction, independent of microtiming.

The accompaniment uses the foreground's attack mask and the shared metrical
grid. It is not a second unrelated random rhythm generator. Every span remains
complete in each voice, with explicit rests and intentional tied sustain.
"""
from dataclasses import replace
from score_core import PPQ,Voice,sounding,rest_span,tied_note
from score_arrangement import merge_common

def interlock(score,source,report,*,drive=.58,depth=.66,levels=()):
    if any(n.locked for v in score.voices for n in v.symbols):raise ValueError('locked score not rearranged')
    m=score.meter
    lead=tuple(sounding(source.voices[0]))
    attacks={n.start for n,_,_ in lead}
    source_parts=source.voices[1:]
    out={v.name:[] for v in score.voices if v.name in ('bass','inner 1','inner 2')}
    programs={v.name:v.program for v in score.voices}
    def write(dest,start,end,pitch,vel,role,art='normal'):
        if end<=start:return
        if pitch is None:dest.extend(rest_span(start,end-start,m,role='rest'))
        else:dest.extend(tied_note(start,end-start,pitch,m,velocity=vel,role=role,articulation=art))
    remembered_pulse=None
    prev_bass=None
    for span in report['harmony']:
        a,b=span['start'],span['end'];bar=a//m.ticks
        e=levels[bar] if levels else .5
        local=report.get('bar_intents',[])[bar] if report.get('bar_intents') else {}
        d=local.get('drive',drive)
        dep=local.get('depth',depth)
        notes=[next(s.pitch for s in v.symbols if s.start<=a<s.end) for v in source_parts]
        pcs=span['pitches']
        # Remember a companion accent cell derived from the opening melody.
        # Choose complementary half-beat positions; reuse on later returns.
        if remembered_pulse is None:
            pivot=(2 if m.numerator>=3 else 1)*PPQ
            remembered_pulse=tuple(t for t in range(PPQ//2,pivot,PPQ//2) if t not in attacks)
            if not remembered_pulse:remembered_pulse=(PPQ//2,)
        # Bass states the harmony at the boundary, then articulates a shared
        # pulse when drive warrants it. Use a held bass for quiet phrases.
        if d<.45 or e<.32:
            write(out['bass'],a,b,notes[0],round(55+18*e),'bass','tenuto')
        else:
            cuts=[a]+[t for t in range(a+PPQ,b,PPQ) if m.weight(t)>=3 or (t not in attacks and d>.64)]
            for i,(t,end) in enumerate(zip(cuts,cuts[1:]+[b])):
                pitch=notes[0]
                # In an animated passage an internal bass attack may move
                # to the fifth. The actual chord boundary keeps its inversion.
                if i>0 and d>.69 and t not in attacks:
                    opts=[q for q in range(35,53) if q%12==pcs[2]]
                    pitch=min(opts,key=lambda q:abs(q-(prev_bass if prev_bass is not None else notes[0])))
                write(out['bass'],t,end,pitch,round(55+18*e+(4 if i==0 else 0)),'bass','normal')
                prev_bass=pitch
        # Keep one harmonic support, the other voice answers at subdivisions
        # in the gaps. Avoid a wall of equally accented simultaneous onsets.
        if d<.45 or dep<.32:
            for j,name in enumerate(('inner 1','inner 2')):
                write(out[name],a,b,notes[j+1],round(42+13*e),'inner','legato')
        else:
            # Alternate the supporting voice by harmonic span. Chord-tone
            # coverage remains stable at the downbeat; response is offset.
            held=(bar+(a%m.ticks)//PPQ)%2
            name=('inner 1','inner 2')[held]
            write(out[name],a,b,notes[held+1],round(42+13*e),'inner','legato')
            other=1-held;name=('inner 1','inner 2')[other]
            cuts=[a]+list(range(a+PPQ//2,b,PPQ//2))+[b]
            for j,(t,end) in enumerate(zip(cuts,cuts[1:])):
                strong=m.weight(t)>=3
                during=any(n.start<=t<stop for n,stop,_ in lead)
                pivot=(2 if m.numerator>=3 else 1)*PPQ
                companion=(t%m.ticks)%pivot in remembered_pulse
                pulse=t not in attacks and (companion or (not during and j%2==1))
                active=(j==0 or (pulse and (d>.55 or j%4==1)))
                write(out[name],t,end,notes[other+1] if active else None,
                    round(40+17*e+(3 if strong else 0)),'inner','normal')
    voices=[]
    for v in score.voices:
        if v.name not in out:voices.append(v);continue
        ns=merge_common(out[v.name])
        # Existing arrangement selected a playable program. Source pitches
        # may differ from the pulse arrangement only by the original bass;
        # explicitly fall back to piano if conservative range is violated.
        from orchestration import RANGES
        lo,hi=RANGES.get(v.program,(0,127))
        program=v.program if all(lo<=n.pitch<=hi for n in ns if n.pitch is not None) else 0
        voices.append(Voice(v.name,program,ns))
    return replace(score,voices=tuple(voices))
