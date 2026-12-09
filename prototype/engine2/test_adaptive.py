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
