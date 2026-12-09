import unittest
from dataclasses import replace
from tonal_score import *
from score_core import *
from metrical_rhythm import RhythmIntent
from score_export import write_score_midi,write_musicxml
import tempfile
from pathlib import Path
import mido

class TonalScoreTests(unittest.TestCase):
    def test_harmony_and_melodic_cadence(self):
        for key in (Key('C'),Key('G'),Key('A','minor'),Key('F','minor')):
            for seed in (7,42,43):
                s,r=compose_score(8,108,seed,Meter(),RhythmIntent(.6,.68),key)
                self.assertEqual(r['harmony'][3]['degree'],5)
                self.assertEqual(r['harmony'][-2]['degree'],5)
                self.assertEqual(r['harmony'][-1]['degree'],1)
                self.assertEqual([n for n in s.voices[0].symbols if n.pitch is not None][-1].pitch%12,key.tonic)
                self.assertEqual(len(s.voices),4)
    def test_nonchord_roles_are_resolved(self):
        for seed in range(6):
            s,r=compose_score(8,108,seed,Meter(),RhythmIntent(.9,.4,.4,.2))
            line=r['melody_roles']
            for i,n in enumerate(line):
                if n['role'] not in ('passing','neighbor'):continue
                self.assertGreater(i,0);self.assertLess(i,len(line)-1)
                self.assertEqual(line[i-1]['role'],'chord_tone')
                self.assertEqual(line[i+1]['role'],'chord_tone')
                self.assertIn(abs(n['pitch']-line[i-1]['pitch']),(1,2))
                self.assertIn(abs(line[i+1]['pitch']-n['pitch']),(1,2))
    def test_voice_independence_and_ranges(self):
        s,r=compose_score(8,108,42,Meter(),RhythmIntent())
        bass,low,high=s.voices[1:]
        for i,(a,b,c) in enumerate(zip(bass.symbols,low.symbols,high.symbols)):
            self.assertLess(a.pitch,b.pitch);self.assertLess(b.pitch,c.pitch)
            self.assertEqual({a.pitch%12,b.pitch%12,c.pitch%12},set(r['harmony'][i]['pitches']))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'s.mid';write_score_midi(p,s)
            channels={m.channel for tr in mido.MidiFile(p).tracks for m in tr if m.type=='program_change'}
            self.assertEqual(len(channels),4)
    def test_meter_and_seed(self):
        for n in (2,3,4):
            a,r=compose_score(5,120,42,Meter(n),RhythmIntent(),Key('D'))
            self.assertEqual(a,compose_score(5,120,42,Meter(n),RhythmIntent(),Key('D'))[0])
            self.assertEqual(a.ticks,5*n*PPQ)
    def test_solo_is_same_written_melody(self):
        score,_=compose_score(8,108,42,Meter(),RhythmIntent())
        solo=replace(score,voices=score.voices[:1])
        self.assertEqual(render_voice(score,score.voices[0]),render_voice(solo,solo.voices[0]))
    def test_minor_dominant_has_leading_tone(self):
        self.assertIn(8,chord(Key('A','minor'),5).pitches)
    def test_explicit_syncopated_tie(self):
        from metrical_rhythm import Slot,slot_symbols
        s=slot_symbols(480,Slot(480,1440,intent='syncopation'),64,Meter(),76,'normal','chord_tone')
        self.assertEqual(len(s),2)
        self.assertTrue(s[0].tie_out and s[1].tie_in)

    def test_all_key_spellings_export(self):
        from score_export import write_musicxml
        import xml.etree.ElementTree as ET
        from audition_score import rhythm_score
        with tempfile.TemporaryDirectory() as d:
            for name in KEYS:
                for mode in ('major','minor'):
                    k=Key(name,mode)
                    s=replace(rhythm_score(2,108,42,Meter(),RhythmIntent()),key=k.name,mode=k.mode)
                    p=Path(d)/'key.mid';x=Path(d)/'key.musicxml'
                    write_score_midi(p,s);write_musicxml(x,s)
                    actual=ET.parse(x).findtext('.//key/fifths')
                    self.assertEqual(int(actual),(FIFTHS_MAJOR if mode=='major' else FIFTHS_MINOR)[k.name])
