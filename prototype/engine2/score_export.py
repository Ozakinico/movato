"""Export score-native MIDI and readable MusicXML, plus metronome comparison.

MIDI uses the exact notated onset grid and tempo map. Articulation changes
note-off only. Voice channels are distinct even for identical GM programs.
"""
from pathlib import Path
from dataclasses import asdict
import json
import xml.etree.ElementTree as ET
import mido
from score_core import PPQ,VALUES,sounding,sounding_end,FIFTHS_MAJOR,FIFTHS_MINOR
from score_groove import performance,expression_cc

def write_score_midi(path,score,*,click=False,expressive=True,groove=None,mix=None):
    mid=mido.MidiFile(type=1,ticks_per_beat=PPQ)
    meta=mido.MidiTrack();mid.tracks.append(meta)
    meta.append(mido.MetaMessage('time_signature',numerator=score.meter.numerator,denominator=score.meter.denominator,time=0))
    key=score.key+('m' if score.mode=='minor' else '')
    meta.append(mido.MetaMessage('key_signature',key=key,time=0))
    prev=0
    for point in score.tempo.points:
        meta.append(mido.MetaMessage('set_tempo',tempo=mido.bpm2tempo(point.bpm),time=point.tick-prev))
        prev=point.tick
    meta.append(mido.MetaMessage('end_of_track',time=score.ticks-prev))
    def emit(track,channel,events):
        last=0
        for t,kind,pitch,vel in sorted(events):
            if kind==1:track.append(mido.Message('control_change',channel=channel,control=pitch,value=vel,time=t-last))
            else:track.append(mido.Message('note_on' if kind else 'note_off',channel=channel,note=pitch,velocity=vel,time=t-last))
            last=t
        track.append(mido.MetaMessage('end_of_track',time=max(0,score.ticks-last)))
    channels=[i for i in range(16) if i!=9]
    for v,ch in zip(score.voices,channels):
        tr=mido.MidiTrack();mid.tracks.append(tr)
        tr.append(mido.MetaMessage('track_name',name=v.name,time=0))
        tr.append(mido.Message('program_change',program=v.program,channel=ch,time=0))
        from score_mix import controls_for
        events=[(t,1,c,value) for t,c,value in controls_for(v,mix,score)]
        for first,start,off,velocity in performance(v,score,groove,expressive):
            events.extend(((start,2,first.pitch,velocity),(off,0,first.pitch,0)))
        if expressive and (mix is None or not mix[v.name].expression):
            events.extend((t,1,number,value) for t,number,value in expression_cc(score,v,groove))
        emit(tr,ch,events)
    if click:
        tr=mido.MidiTrack();mid.tracks.append(tr)
        tr.append(mido.MetaMessage('track_name',name='Metronome (diagnostic)',time=0))
        events=[]
        for t in range(0,score.ticks,PPQ):
            w=score.meter.weight(t);pitch=76 if w==4 else 77
            events.extend(((t,2,pitch,83 if w==4 else 66 if w==3 else 54),(t+PPQ//12,0,pitch,0)))
        emit(tr,9,events)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);mid.save(str(path))

def child(node,tag,text=None,**attrs):
    el=ET.SubElement(node,tag,attrs)
    if text is not None:el.text=str(text)
    return el

def spelling(pitch,fifths):
    # Prefer the diatonic spelling implied by the key signature.
    letters='CDEFGAB';natural=(0,2,4,5,7,9,11)
    changes={x:0 for x in letters}
    order='FCGDAEB' if fifths>=0 else 'BEADGCF'
    for x in order[:abs(fifths)]:changes[x]=1 if fifths>=0 else -1
    choices=[]
    for i,letter in enumerate(letters):
        for alter in (-1,0,1):
            if (natural[i]+alter)%12==pitch%12:
                octave=(pitch-natural[i]-alter)//12-1
                cost=abs(alter-changes[letter])*2+abs(alter)*.2
                if alter and (alter>0)!=(fifths>=0):cost+=.15
                choices.append((cost,letter,alter,octave))
    _,letter,alter,octave=min(choices)
    return letter,alter,octave

def write_musicxml(path,score):
    root=ET.Element('score-partwise',version='4.0')
    parts=child(root,'part-list')
    for i,v in enumerate(score.voices,1):
        sp=child(parts,'score-part',id=f'P{i}')
        child(sp,'part-name',v.name)
    fifths=(FIFTHS_MINOR if score.mode=='minor' else FIFTHS_MAJOR)[score.key]
    for i,v in enumerate(score.voices,1):
        part=child(root,'part',id=f'P{i}')
        for bar in range(score.bars):
            measure=child(part,'measure',number=str(bar+1))
            if bar==0:
                a=child(measure,'attributes');child(a,'divisions',PPQ)
                k=child(a,'key');child(k,'fifths',fifths);child(k,'mode',score.mode)
                t=child(a,'time');child(t,'beats',score.meter.numerator);child(t,'beat-type',score.meter.denominator)
                c=child(a,'clef');child(c,'sign','F' if v.name=='bass' else 'G');child(c,'line',4 if v.name=='bass' else 2)
            start=bar*score.meter.ticks;end=start+score.meter.ticks
            if i==1:
                for tempo in score.tempo.points:
                    if start<=tempo.tick<end:
                        d=child(measure,'direction',placement='above')
                        dt=child(d,'direction-type');met=child(dt,'metronome')
                        child(met,'beat-unit','quarter');child(met,'per-minute',tempo.bpm)
                        if tempo.tick!=start:child(d,'offset',tempo.tick-start)
                        child(d,'sound',tempo=str(tempo.bpm))
            for s in v.symbols:
                if not start<=s.start<end:continue
                n=child(measure,'note')
                if s.pitch is None:child(n,'rest')
                else:
                    p=child(n,'pitch');step,alt,octave=spelling(s.pitch,fifths)
                    child(p,'step',step)
                    if alt:child(p,'alter',alt)
                    child(p,'octave',octave)
                child(n,'duration',s.duration)
                if s.tie_in:child(n,'tie',type='stop')
                if s.tie_out:child(n,'tie',type='start')
                typ,dots=VALUES[s.duration];child(n,'type',typ)
                for _ in range(dots):child(n,'dot')
                if s.tie_in or s.tie_out or (s.pitch is not None and s.articulation in ('staccato','tenuto','accent')):
                    nt=child(n,'notations')
                    if s.tie_in:child(nt,'tied',type='stop')
                    if s.tie_out:child(nt,'tied',type='start')
                    if s.pitch is not None and s.articulation in ('staccato','tenuto','accent'):
                        child(child(nt,'articulations'),s.articulation)
    ET.indent(root)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)

def score_json(score):
    d=asdict(score)
    d['ppq']=PPQ
    for v in d['voices']:
        for s in v['symbols']:
            bar,beat=score.meter.position(s['start'])
            s.update(measure=bar,beat=str(beat),metrical_weight=score.meter.weight(s['start']),note_type=VALUES[s['duration']][0],dots=VALUES[s['duration']][1])
    return d

def score_from_json(data):
    """Reopen our exported score, ignoring derived display-only fields."""
    from dataclasses import fields
    from score_core import Meter,Tempo,TempoMap,Score,Voice,Symbol
    if data.get('ppq')!=PPQ:raise ValueError('unsupported or missing score resolution')
    names={f.name for f in fields(Symbol)}
    voices=tuple(Voice(v['name'],v['program'],tuple(Symbol(**{k:x for k,x in s.items() if k in names}) for s in v['symbols']))
        for v in data['voices'])
    return Score(Meter(**data['meter']),TempoMap(tuple(Tempo(**x) for x in data['tempo']['points'])),
        data['bars'],voices,data['key'],data['mode'])

def save_score(base,score,soundfont=None,*,analysis=None,groove=None,mix=None,stems=False,expressive=True):
    from export_take import render
    base=Path(base);base.parent.mkdir(parents=True,exist_ok=True)
    midi=base.with_suffix('.mid');click=base.with_suffix('.click.mid')
    write_score_midi(midi,score,groove=groove,mix=mix,expressive=expressive);write_score_midi(click,score,click=True,groove=groove,mix=mix,expressive=expressive)
    write_musicxml(base.with_suffix('.musicxml'),score)
    data=score_json(score)
    data['expressive_gate']=expressive
    if analysis is not None:data['analysis']=analysis
    if mix is not None:data['mix']={name:asdict(c) for name,c in mix.items()}
    if groove is not None:
        data['performance']={'groove':asdict(groove),'voices':{v.name:[dict(notated_tick=n.start,performed_tick=t,end_tick=end,velocity=vel) for n,t,end,vel in performance(v,score,groove)] for v in score.voices}}
    path=base.with_suffix('.json');path.write_text(json.dumps(data,indent=2),encoding='utf8')
    if soundfont:
        data['audio']={'music':render(midi,base.with_suffix('.wav'),soundfont),
                       'click':render(click,base.with_suffix('.click.wav'),soundfont)}
        if stems:
            if mix is None:raise ValueError('stem balancing needs a mix plan')
            from score_mix import render_stems
            data['stem_balance']=render_stems(base,score,soundfont,mix,groove,expressive=expressive)
        path.write_text(json.dumps(data,indent=2),encoding='utf8')
    return data
