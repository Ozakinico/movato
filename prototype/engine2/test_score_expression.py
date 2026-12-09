import unittest,tempfile
from pathlib import Path
from dataclasses import replace
import mido
from score_core import *
from metrical_rhythm import RhythmIntent
from expectant_score import MusicalIntent,compose_expectant
from score_groove import Groove,warped,performance
from score_arrangement import arrange_score,section_levels
from score_export import write_score_midi

def line(s):
    return sorted((n.start,n.pitch,end) for v in s.voices if v.name=='melody' or v.name.startswith('lead ') for n,end,_ in sounding(v))

class ExpressionTests(unittest.TestCase):
    def test_monotone_shared_swing(self):
        g=Groove(.16,.5)
        self.assertEqual(warped(PPQ,g),PPQ)
        self.assertGreater(warped(PPQ//2,g),PPQ//2)
        self.assertTrue(all(warped(i,g)<=warped(i+1,g) for i in range(2*PPQ)))
    def test_locked_and_score_immutable(self):
        v=Voice('melody',0,(Symbol(0,480,60),Symbol(480,480,62,locked=True),Symbol(960,2880,64)))
        s=Score(Meter(),TempoMap(),1,(v,))
        original=v.symbols
        played=performance(v,s,Groove(.16,.9))
        self.assertEqual(played[1][1:],(480,912,76))
        self.assertEqual(v.symbols,original)
        self.assertTrue(all(a[2]<=b[1] for a,b in zip(played,played[1:])))
    def test_arrangement_preserves_foreground_and_meter(self):
        s,r=compose_expectant(12,108,42,Meter(),MusicalIntent())
        for ensemble in ('compact','chamber','orchestral','electronic'):
            a,sections=arrange_score(s,r,42,ensemble=ensemble,depth=.85,drive=.75,levels=section_levels(12,'expansive'),full=True)
            self.assertEqual(line(s),line(a))
            self.assertEqual(a.ticks,s.ticks)
            self.assertEqual(sections[-1]['end_measure'],12)
            self.assertTrue(all(v.symbols[-1].end==a.ticks for v in a.voices))
    def test_voice_path_below_lead_and_complete(self):
        s,r=compose_expectant(8,108,42,Meter(),MusicalIntent())
        fg=tuple(sounding(s.voices[0]))
        for h in r['harmony']:
            b,lo,hi=h['voicing']
            self.assertTrue(b<lo<hi)
            self.assertEqual({x%12 for x in (b,lo,hi)},set(h['pitches']))
            self.assertTrue(all(hi<n.pitch for n,end,_ in fg if n.start<h['end'] and end>h['start']))
    def test_groove_export_keeps_time_and_notes(self):
        s,r=compose_expectant(8,108,42,Meter(),MusicalIntent(RhythmIntent(.85,.45,.4,.15)))
        a,_=arrange_score(s,r,42,drive=.8,full=False)
        g=Groove(.14,.5,.8,section_levels(8,'rhythmic'))
        for v in a.voices:
            out=performance(v,a,g)
            self.assertTrue(all(x[1]<x[2]<=a.ticks for x in out))
            self.assertTrue(all(x[2]<=y[1] for x,y in zip(out,out[1:])))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'g.mid';write_score_midi(path,a,groove=g,click=True)
            mid=mido.MidiFile(path)
            self.assertTrue(any(n.type=='control_change' and n.control==11 for tr in mid.tracks for n in tr))
            for tr in mid.tracks:self.assertEqual(sum(n.time for n in tr),a.ticks)
