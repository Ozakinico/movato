import unittest
from dataclasses import replace
from score_core import *
from tonal_score import Key,chord
from metrical_rhythm import RhythmIntent
from expectation import pitch_prior,expectation_cost,neural_prior
from expectant_score import MusicalIntent,compose_expectant
from events import Event

class ExpectationTests(unittest.TestCase):
    def test_leading_tone_prefers_resolution(self):
        p=pitch_prior(Key('C'),chord(Key('C'),1),[60,64,67,72],71,2,structural=True,arrival=True)
        self.assertGreater(p[72],p[67])
        self.assertAlmostEqual(sum(p.values()),1.)
    def test_leap_recovery_prior(self):
        p=pitch_prior(Key('C'),chord(Key('C'),1),[64,67,69,72],67,7)
        self.assertGreater(p[64],p[72])
    def test_score_and_cadences(self):
        for key in (Key('C'),Key('D'),Key('A','minor')):
            for seed in (7,42,43):
                s,r=compose_expectant(8,108,seed,Meter(),MusicalIntent(),key)
                self.assertEqual(r['harmony'][-1]['degree'],1)
                self.assertEqual(r['melody'][-1]['pitch']%12,key.tonic)
                self.assertTrue(all(x['expectation_bits']>=0 for x in r['melody']))
                for a,b in zip(r['harmony'],r['harmony'][1:]):self.assertEqual(a['end'],b['start'])
                self.assertEqual(r['harmony'][-1]['end'],s.ticks)
                for n in s.voices[0].symbols:
                    self.assertLess(n.start//s.meter.ticks,(n.end-1)//s.meter.ticks+1)
    def test_nonchord_resolution(self):
        s,r=compose_expectant(8,120,42,Meter(),MusicalIntent(RhythmIntent(.85,.4,.4,.2)))
        ns=r['melody']
        for i,n in enumerate(ns):
            if n['role'] in ('passing','neighbor'):
                self.assertGreater(i,0);self.assertLess(i,len(ns)-1)
                for j in (i-1,i+1):
                    self.assertEqual(ns[j]['role'],'chord_tone')
                    self.assertIn(abs(ns[j]['pitch']-n['pitch']),(1,2))
    def test_seed_repeatability_and_different_meters(self):
        p=MusicalIntent()
        for meter in (Meter(2),Meter(3),Meter(4)):
            a=compose_expectant(4,108,42,meter,p)
            self.assertEqual(a,compose_expectant(4,108,42,meter,p))
            self.assertNotEqual(a[0],compose_expectant(4,108,43,meter,p)[0])
    def test_neural_prior_real_intervals(self):
        ns=[Event(i*.5,.4,60+i*2,0) for i in range(5)]
        self.assertGreater(neural_prior(ns,0,120)[2],0)
        s,r=compose_expectant(4,120,42,Meter(),MusicalIntent(),model_notes=ns)
        self.assertEqual(r['model_proposal_notes'],5)
        self.assertIn(2,r['model_interval_prior'])
        self.assertIsInstance(r['model_changed_selected_melody'],bool)
