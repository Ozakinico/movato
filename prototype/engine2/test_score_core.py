import unittest,tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
import mido
from score_core import *
from metrical_rhythm import *
from score_export import write_score_midi,write_musicxml
from audition_score import rhythm_score

class ScoreTests(unittest.TestCase):
    def test_meter_position_and_hierarchy(self):
        m=Meter()
        self.assertEqual(m.position(5*PPQ),(2,2))
        self.assertEqual([m.weight(i*PPQ) for i in range(4)],[4,2,3,2])
        self.assertEqual(Meter(3).position(3*PPQ),(2,1))
    def test_tempo_map(self):
        t=TempoMap((Tempo(0,120),Tempo(4*PPQ,60)))
        self.assertAlmostEqual(t.seconds(6*PPQ),4.)
    def test_notated_and_performed_duration_differ(self):
        v=Voice('lead',0,(Symbol(0,PPQ,60,articulation='staccato'),Symbol(PPQ,3*PPQ,None)))
        s=Score(Meter(),TempoMap((Tempo(0,120),)),1,(v,))
        self.assertEqual(v.symbols[0].duration,PPQ)
        self.assertAlmostEqual(render_voice(s,v)[0].duration,.24,delta=60/(120*PPQ))
        self.assertAlmostEqual(render_voice(s,v,expressive=False)[0].duration,.5)
    def test_explicit_tie(self):
        m=Meter();ns=rest_span(0,3*PPQ,m)+tied_note(3*PPQ,2*PPQ,64,m)+rest_span(5*PPQ,3*PPQ,m)
        v=Voice('lead',0,ns);s=Score(m,TempoMap((Tempo(0,120),)),2,(v,))
        out=render_voice(s,v,expressive=False)
        self.assertEqual(len(out),1);self.assertAlmostEqual(out[0].duration,1.)
    def test_invalid_scores_rejected(self):
        m=Meter();t=TempoMap()
        for seq in ((Symbol(0,PPQ,60),),(Symbol(0,3*PPQ,60),Symbol(3*PPQ,2*PPQ,60)),
                    (Symbol(0,4*PPQ,60,tie_in=True),)):
            with self.assertRaises(ValueError):Score(m,t,1,(Voice('bad',0,seq),))
    def test_measure_rhythm_many_conditions(self):
        for meter in (Meter(2),Meter(3),Meter(4)):
            for seed in (7,42,43):
                for p in (RhythmIntent(.2,.85),RhythmIntent(.9,.3,.0,.3),RhythmIntent(.7,.5,1.,.15)):
                    s=rhythm_score(8,108,seed,meter,p)
                    for n in s.voices[0].symbols:
                        self.assertEqual(n.start//meter.ticks,(n.end-1)//meter.ticks)
                        if n.intent!='syncopation':self.assertTrue(legal_value(meter,n.start%meter.ticks,n.duration))
                    self.assertTrue(all(s.voices[0].symbols))
    def test_deliberate_syncopation(self):
        c=RhythmComposer(4)
        slots=(Slot(0,PPQ),Slot(PPQ,PPQ),Slot(2*PPQ,2*PPQ))
        result=c.syncopate(slots,RhythmIntent(syncopation=1.))
        self.assertTrue(any(x.intent=='syncopation' for x in result))
        self.assertEqual(sum(x.duration for x in result),4*PPQ)
        self.assertEqual(c.syncopate(slots,RhythmIntent(syncopation=0.)),slots)
    def test_score_export(self):
        s=rhythm_score(4,108,42,Meter(),RhythmIntent())
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.mid';x=Path(d)/'test.musicxml'
            write_score_midi(p,s,click=True);write_musicxml(x,s)
            mid=mido.MidiFile(p)
            self.assertEqual(mid.ticks_per_beat,PPQ)
            self.assertTrue(any(m.type=='time_signature' and m.numerator==4 for m in mid.tracks[0]))
            self.assertEqual(sum(m.type=='note_on' and m.velocity>0 for m in mid.tracks[-1]),16)
            root=ET.parse(x).getroot()
            for measure in root.findall('.//measure'):
                self.assertEqual(sum(int(n.findtext('duration')) for n in measure.findall('note')),4*PPQ)
    def test_seed_and_tempo_invariance(self):
        p=RhythmIntent()
        a=rhythm_score(8,108,42,Meter(),p);b=rhythm_score(8,150,42,Meter(),p)
        self.assertEqual(a.voices,b.voices)
        self.assertNotEqual(a.voices,rhythm_score(8,108,43,Meter(),p).voices)

    def test_variable_tempo_midi_and_render_consistency(self):
        from midi_io import read_midi
        m=Meter()
        v=Voice('lead',0,(Symbol(0,2*PPQ,60,articulation='tenuto'),Symbol(2*PPQ,2*PPQ,None)))
        s=Score(m,TempoMap((Tempo(0,120),Tempo(PPQ,60))),1,(v,),key='D')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'tempo.mid';write_score_midi(path,s)
            out=read_midi(path)
            self.assertEqual(len(out),1)
            self.assertAlmostEqual(out[0].duration,render_voice(s,v)[0].duration,places=6)
            tick=0
            for msg in mido.MidiFile(path).tracks[0]:
                tick+=msg.time
                if msg.type=='key_signature':self.assertEqual(tick,0)
