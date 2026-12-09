import unittest
from melody_phrase import PhraseComposer,neural_subjects,metrics
from audition_melody import audition,partition,controls,generate_proposal
from audition_adaptive import expression
from events import Event

class MelodyPhraseTests(unittest.TestCase):
    def test_partition(self):
        for n in range(4,65):
            for p in range(4,9):
                parts=partition(n,p)
                self.assertEqual(sum(parts),n)
                self.assertTrue(all(4<=x<=8 for x in parts))
    def test_phrase_continuity_and_cadence(self):
        for seed in (7,42,43,91):
            notes,trace,key=audition(12,6,108,seed,'intimate',40,candidates=4)
            self.assertEqual(len(trace),2)
            self.assertEqual([r['bars'] for r in trace],[6,6])
            self.assertTrue(all(a.end<=b.start+1e-8 for a,b in zip(notes,notes[1:])))
            self.assertEqual(notes[-1].pitch%12,key[0])
            m=metrics(notes,108)
            self.assertLessEqual(m['max_interval'],7)
            self.assertGreaterEqual(m['distinct_pitches'],4)
            self.assertLessEqual(m['wide_zigzag_fraction'],.25)
            self.assertGreaterEqual(m['step_or_repeat_fraction'],.50)
    def test_seed_reproducibility_and_diversity(self):
        a=audition(4,4,108,42,'intimate',40,candidates=3)
        self.assertEqual(a,audition(4,4,108,42,'intimate',40,candidates=3))
        self.assertNotEqual(a[0],audition(4,4,108,43,'intimate',40,candidates=3)[0])
        self.assertNotEqual(a[0],audition(4,4,108,42,'rhythmic',40,candidates=3)[0])
    def test_neural_material_extraction(self):
        notes=[Event(i*.5,.40,p,40) for i,p in enumerate((64,66,69,67,65,64))]
        self.assertTrue(neural_subjects(notes,40,120))
        self.assertFalse(neural_subjects([Event(i*.5,.4,60 if i%2 else 84,40) for i in range(8)],40,120))
        v,p=expression('intimate',2,4,120)
        composer=PhraseComposer(42,40)
        chosen,pool=composer.compose(4,120,p,(notes,),candidates=5,closing=True)
        self.assertTrue(any(c.subject.source=='ai' for c in pool))
        self.assertTrue(any(c.subject.source=='rule' for c in pool))
        self.assertIn(chosen,pool)
    def test_slow_neural_windows_and_context(self):
        class Model:
            def __init__(self):self.calls=[]
            def generate(self,seconds,seed,**kw):
                self.calls.append((seconds,kw['history_seconds']))
                return [Event(0,.5,64,40),Event(.7,.5,66,40),Event(1.4,.5,69,40)]
        model=Model();_,p=expression('intimate',2,8,43)
        out=generate_proposal(model,40,43,8,42,p,(0,'major'),(),0.)
        self.assertGreater(len(model.calls),1)
        self.assertTrue(all(s+h<=30 for s,h in model.calls))
        self.assertGreater(out[-1].start,0)
    def test_midi_controls_and_range(self):
        from midi_io import write_midi,read_midi
        from pathlib import Path
        import tempfile
        ns,trace,key=audition(5,5,120,42,'suspended',40,candidates=3)
        self.assertTrue(all(n.program==40 and n.end<=10.+1e-8 for n in ns))
        self.assertTrue(controls(ns,trace,120,40))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'solo.mid'
            write_midi(path,ns,120,controls=controls(ns,trace,120,40))
            self.assertEqual(len(read_midi(path)),len(ns))
    def test_subject_persists_across_phrases(self):
        _,p=expression('intimate',2,8,108)
        c=PhraseComposer(42)
        a,_=c.compose(4,108,p,candidates=3)
        original=c.subject
        b,_=c.compose(4,108,p,candidates=3,closing=True)
        self.assertEqual(c.subject,original)
        self.assertLessEqual(abs(a.notes[-1].pitch-b.notes[0].pitch),7)

    def test_lyrical_rhythm_has_structural_duration_and_contrast(self):
        for seed in (7,42,43,91):
            ns,trace,_=audition(12,6,108,seed,'intimate',40,candidates=4)
            m=metrics(ns,108)
            self.assertGreaterEqual(m['held_fraction'],.25)
            self.assertGreaterEqual(m['median_note_beats'],.90)
            self.assertGreater(len({round(n.duration*108/60,1) for n in ns}),2)
    def test_tempo_scales_attack_density(self):
        _,p=expression('intimate',2,8,108)
        a=PhraseComposer(42);b=PhraseComposer(42)
        s=a.new_subject(p)
        fast=b.make_rhythm(8,p,s,210)
        slow=a.make_rhythm(8,p,s,70)
        self.assertLessEqual(len(fast),len(slow))
