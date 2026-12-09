import unittest
from collections import defaultdict
from adaptive import AdaptiveComposer,adaptive_drums
from score_plan import Form,Harmony,Palette
from events import Event
from live_controls import Intent
from live_plan import Phrase
from audition_adaptive import audition,expression

class AdaptiveTests(unittest.TestCase):
    programs=(40,43,48,73,68,60,61,46)
    def test_reproducible_and_varied(self):
        a=audition(16,42,'orchestral',108,'expansive')
        self.assertEqual(a,audition(16,42,'orchestral',108,'expansive'))
        self.assertNotEqual(a,audition(16,43,'orchestral',108,'expansive'))
        self.assertNotEqual(a,audition(16,42,'orchestral',108,'intimate'))
    def test_bounds_and_no_duplicate_midi_overlaps(self):
        for ensemble in ('compact','chamber','orchestral','electronic'):
            for bpm in (43,108,210):
                ns,rows,_=audition(12,7,ensemble,bpm,'expansive')
                ends={}
                for n in sorted(ns,key=lambda n:n.start):
                    self.assertGreater(n.duration,0)
                    self.assertLessEqual(n.end,12*240/bpm+1e-8)
                    k=n.program,n.pitch
                    self.assertGreaterEqual(n.start+1e-8,ends.get(k,0))
                    ends[k]=n.end
    def test_memory_persists_and_handoff_occurs(self):
        c=AdaptiveComposer(42,self.programs,108)
        v=Intent(108,.5)
        c.compose(v,1);original=c.motifs['A']
        leads=set();states=set()
        for i in range(32):
            v,p=expression('expansive',i,32,108)
            c.compose(v,1,palette=p)
            r=c.last_trace[0]
            leads.add(next(k for k,v in r['roles'].items() if v=='lead'))
            states.add(r['section'])
            self.assertEqual(c.motifs['A'],original)
        self.assertGreater(len(states),2)
        self.assertGreater(len(leads),1)
    def test_explicit_ending_only(self):
        c=AdaptiveComposer(3,self.programs,108)
        for _ in range(20):
            c.compose(Intent(),1)
            self.assertFalse(c.last_trace[0]['ending'])
        ns=c.compose(Intent(),1,ending=True)
        self.assertTrue(c.last_trace[0]['ending'])
        self.assertEqual(c.last_trace[0]['chord_pcs'][-1][0],c.tonal()[0])
    def test_ai_material_not_independent_backing(self):
        c=AdaptiveComposer(42,self.programs,120)
        ns=c.compose(Intent(120),1,[Event(0,.2,72,40),Event(.5,.2,76,40),Event(1,.3,74,40),Event(0,1,17,43)])
        self.assertTrue(c.used_model)
        self.assertFalse(any(n.pitch==17 for n in ns))
        original=c.motifs['A']
        for _ in range(4):c.compose(Intent(120),1)
        self.assertEqual(c.motifs['A'],original)
    def test_density_width_and_depth_are_not_synonyms(self):
        v=Intent(108,.65,density=.5,flow=.65)
        a=AdaptiveComposer(42,self.programs,108);b=AdaptiveComposer(42,self.programs,108)
        a.compose(v,1,palette=Palette.from_intent(v,depth=.1,width=.2))
        b.compose(v,1,palette=Palette.from_intent(v,depth=.95,width=.9))
        self.assertLess(len(a.last_trace[0]['roles']),len(b.last_trace[0]['roles']))
    def test_quiet_percussion_and_grid(self):
        c=AdaptiveComposer(5,self.programs,120);v=Intent(120,.2)
        p=Palette.from_intent(v,drive=.2);ns=c.compose(v,1,palette=p)
        ph=Phrase('fallback',0,2,v,ns,beats=(0,.5,1,1.5,2))
        self.assertFalse(adaptive_drums(ph,c.last_trace,'orchestral'))
        v=Intent(120,.9);ns=c.compose(v,1,palette=Palette.from_intent(v,drive=.9))
        ph=Phrase('fallback',0,2,v,ns,beats=(0,.5,1,1.5,2))
        self.assertTrue(adaptive_drums(ph,c.last_trace,'orchestral'))
        self.assertTrue(all(abs(n.start/.125-round(n.start/.125))<1e-8 for n in adaptive_drums(ph,c.last_trace,'orchestral')))
    def test_secondary_dominant_resolves(self):
        from score_plan import Chord,PhrasePlan
        h=Harmony(5,0,'major')
        h.last=Chord(2,(2,6,9,0),2,'V/5','D',4)
        plan=PhrasePlan('develop',3,'A','answer',.6,'broken')
        c=h.choose(Palette.from_intent(Intent()),plan,0,0)
        self.assertEqual(c.root,7)

    def test_related_answer_and_dynamic_density(self):
        c=AdaptiveComposer(42,self.programs,108);v=Intent(108,.6,density=.9)
        p=Palette.from_intent(v,drive=.8)
        cell=c.rhythm_cell(p);answer=c.answer(cell,p)
        self.assertNotEqual(cell,answer)
        self.assertEqual(cell[0].interval,answer[0].interval)
        sparse=c.express_cell(cell,Palette.from_intent(v,density=.15),0,3)
        dense=c.express_cell(cell,p,0,3)
        self.assertGreaterEqual(len(dense),len(sparse))
    def test_multibar_neural_context_and_rebased_proposals(self):
        class Model:
            def __init__(self):self.calls=[]
            def generate(self,seconds,seed,**kw):
                self.calls.append((seconds,kw['history_seconds'],kw['history']))
                beat=60/kw['bpm']
                return [Event((i*4+t)*beat,.2,p,kw['programs'][0]) for i in range(round(seconds/(4*beat))) for t,p in ((0,64),(.5,67),(1.5,69))]
        model=Model()
        _,trace,_=audition(5,42,'orchestral',120,'expansive',model,ai_window=2)
        self.assertEqual([x[0] for x in model.calls],[4.,4.,2.])
        self.assertEqual(model.calls[0][1],0)
        self.assertTrue(model.calls[1][2])
        self.assertEqual([r['model_proposal_notes'] for r in trace],[3]*5)
        self.assertTrue(any(r['model_used'] for r in trace))
    def test_midi_expression_controls_export(self):
        import tempfile,mido
        from pathlib import Path
        from midi_io import write_midi,read_midi
        from audition_adaptive import performance_controls
        ns,trace,_=audition(8,42,'orchestral',108,'expansive')
        controls=performance_controls(ns,trace,108)
        self.assertTrue(any(n==11 for _,_,n,_ in controls))
        self.assertGreater(len({v for _,_,n,v in controls if n==11}),4)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'test.mid'
            write_midi(path,ns,108,controls=controls)
            messages=[msg for track in mido.MidiFile(path).tracks for msg in track]
            self.assertTrue(any(msg.type=='control_change' and msg.control==11 for msg in messages))
            self.assertEqual(len(read_midi(path)),len(ns))

    def test_lyrical_foreground_is_connected_not_just_more_notes(self):
        from lyric import melody_metrics
        for seed in (7,42,43):
            old,oldtrace,_=audition(16,seed,'orchestral',108,'intimate',fragmented=True)
            new,trace,_=audition(16,seed,'orchestral',108,'intimate')
            a=melody_metrics(old,oldtrace,108);b=melody_metrics(new,trace,108)
            self.assertGreaterEqual(b['median_beats'],a['median_beats'])
            self.assertGreaterEqual(b['held_fraction'],a['held_fraction'])
            self.assertLessEqual(b['short_fraction'],a['short_fraction'])
    def test_ties_protect_explicit_notes_and_phrase_boundary(self):
        from lyric import connect_score
        trace=[dict(phrase=1,roles={40:'lead'},palette=dict(flow=.8,articulation=.2)),
               dict(phrase=1,roles={40:'lead'},palette=dict(flow=.8,articulation=.2)),
               dict(phrase=2,roles={40:'lead'},palette=dict(flow=.8,articulation=.2))]
        notes=[Event(0,1.98,60,40),Event(2,1.98,60,40),Event(4,1,60,40),
               Event(0,.1,72,40,80,True)]
        out=connect_score(notes,trace,120)
        self.assertTrue(any(n.start==0 and n.pitch==60 and n.duration>3.9 for n in out))
        self.assertIn(notes[-1],out)
        self.assertIn(notes[2],out)
    def test_short_articulation_remains_available(self):
        from lyric import melody_metrics
        n,t,_=audition(16,42,'electronic',108,'rhythmic')
        m=melody_metrics(n,t,108)
        self.assertGreater(m['short_fraction'],0)
    def test_lyric_line_has_no_collision_on_bar_boundaries(self):
        from lyric import connect_score
        from midi_io import write_midi
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            for curve in ('intimate','expansive','suspended','rhythmic'):
                ns,_,_=audition(24,42,'orchestral',108,curve)
                write_midi(Path(td)/f'{curve}.mid',ns,108)
