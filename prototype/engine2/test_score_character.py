import unittest,tempfile
from pathlib import Path
from score_core import *
from tonal_score import Key,phrase_boundaries
from metrical_rhythm import RhythmIntent,legal_value
from expectant_score import MusicalIntent
from motif_score import make_motif_plan,rhythm_metrics
from audition_score_v2 import make_studies
from score_groove import performance
from score_export import write_score_midi,write_musicxml

def foreground(score):
    return sorted((n.start,n.pitch,end) for v in score.voices if v.name=='melody' or v.name.startswith('lead ') for n,end,_ in sounding(v))

class CharacterTests(unittest.TestCase):
    def test_rhythm_variety_and_exact_measure(self):
        p=MusicalIntent(RhythmIntent(.52,.72,.25,.18))
        for meter in (Meter(2),Meter(3),Meter(4)):
            for seed in (7,42,43):
                patterns,labels=make_motif_plan(12,meter,(p,)*12,phrase_boundaries(12),seed)
                for bar in patterns:
                    self.assertEqual(sum(s.duration for s in bar),meter.ticks)
                    for s in bar:
                        if s.intent!='syncopation':self.assertTrue(legal_value(meter,s.offset,s.duration))
                m=rhythm_metrics(patterns)
                self.assertGreaterEqual(m['distinct_patterns'],2)
                self.assertGreaterEqual(len(m['distinct_values']),2)
    def test_opening_motif_returns(self):
        p=MusicalIntent()
        patterns,labels=make_motif_plan(12,Meter(),(p,)*12,phrase_boundaries(12),42)
        self.assertEqual(patterns[0][:sum(s.offset<2*PPQ for s in patterns[0])],tuple(s for s in patterns[2] if s.offset<2*PPQ))
        self.assertIn('return',labels)
    def test_studies_preserve_foreground_and_export(self):
        p=MusicalIntent(RhythmIntent(.52,.72,.25,.18))
        studies=make_studies(8,108,42,Meter(),p,Key(),0,'orchestral','expansive',.06,.25,character_score=True,candidates=2)
        lead=foreground(studies['melody'][0])
        self.assertTrue(lead)
        for name,(score,report,g) in studies.items():
            self.assertEqual(foreground(score),lead)
            self.assertGreaterEqual(len(report['character_candidates']),1)
            for v in score.voices:
                self.assertTrue(all(a[2]<=b[1] for a,b in zip(performance(v,score,g),performance(v,score,g)[1:])))
            with tempfile.TemporaryDirectory() as d:
                write_score_midi(Path(d)/'s.mid',score,groove=g);write_musicxml(Path(d)/'s.musicxml',score)
    def test_new_score_is_not_old_score(self):
        p=MusicalIntent()
        args=(8,108,42,Meter(),p,Key(),0,'compact','steady',.06,.25)
        old=make_studies(*args)
        new=make_studies(*args,character_score=True,candidates=2)
        self.assertNotEqual(foreground(old['melody'][0]),foreground(new['melody'][0]))
        self.assertEqual(new,make_studies(*args,character_score=True,candidates=2))
    def test_minor_three_four_and_interlock(self):
        s=make_studies(8,108,43,Meter(3),MusicalIntent(RhythmIntent(.70,.45,.4,.2),drive=.8),Key('A','minor'),0,'chamber','rhythmic',.12,.2,character_score=True,candidates=2)
        lead=foreground(s['melody'][0])
        self.assertEqual(lead[-1][1]%12,9)
        a=s['groove'][0]
        self.assertTrue(any(n.pitch is None for v in a.voices if v.name.startswith('inner') for n in v.symbols))
        self.assertTrue(all(v.symbols[-1].end==a.ticks for v in a.voices))

    def test_diagnostics_count_actual_score(self):
        from compare_score_v3 import compare
        report=compare(8,108,42)
        for key in ('v2','v3'):
            d=report[key]
            self.assertEqual(sum(d['duration_counts'].values()),d['melody_attacks'])
            self.assertGreaterEqual(d['accompaniment_off_melody_fraction'],0)
            self.assertLessEqual(d['accompaniment_off_melody_fraction'],1)
