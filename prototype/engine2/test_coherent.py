import unittest
from coherent import Composer
from events import Event
from live_controls import Intent

class CoherentTests(unittest.TestCase):
    programs=(40,43,48,73,68,60,61,46)
    def test_harmonic_foundation_stays_identical_with_or_without_model(self):
        a,b=Composer(42,self.programs,120),Composer(42,self.programs,120)
        v=Intent(120,.6)
        model=[Event(0,.2,72,40),Event(.5,.2,76,40),Event(1,.2,74,40)]
        # Harmony of the same bar is planned before melodic proposals are consumed.
        x=a.compose(v,1);y=b.compose(v,1,model)
        self.assertTrue(b.used_model)
        self.assertEqual([n for n in x if n.program in self.programs[1:3]],
                         [n for n in y if n.program in self.programs[1:3]])
        self.assertEqual(a.tonal(),b.tonal())
    def test_model_is_not_an_independent_arrangement(self):
        c=Composer(42,self.programs,120)
        v=Intent(120,.6)
        notes=c.compose(v,1,[Event(0,.2,72,40),Event(.5,.2,78,40),Event(1,.2,73,40),Event(0,2,17,43)])
        self.assertTrue(c.used_model)
        self.assertFalse(any(n.pitch==17 for n in notes))
        self.assertTrue(all(n.pitch%12 in c.scale for n in notes))
        self.assertTrue(all(n.end<=2+1e-9 for n in notes))
    def test_continuous_key_and_monophonic_lead(self):
        c=Composer(13,self.programs,120)
        key=c.tonal()
        for i in range(20):
            notes=c.compose(Intent(120,(i%5)/4),1)
            lead=[n for n in notes if n.program==40]
            self.assertTrue(lead)
            self.assertTrue(all(a.end<=b.start+1e-9 for a,b in zip(lead,lead[1:])))
            self.assertEqual(c.tonal(),key)
            self.assertTrue(all(n.pitch%12 in c.scale for n in notes))
    def test_invalid_proposal_is_not_counted(self):
        c=Composer(42,self.programs,120)
        self.assertTrue(c.compose(Intent(120),1,[Event(0,.2,72,40)]))
        self.assertFalse(c.used_model)
    def test_seed_and_expression_change_material(self):
        v=Intent(120,.2,density=.2,flow=.8)
        a=Composer(42,self.programs,120)
        b=Composer(43,self.programs,120)
        self.assertNotEqual(a.compose(v,4),b.compose(v,4))
        c=Composer(42,self.programs,120);d=Composer(42,self.programs,120)
        self.assertEqual(c.compose(v,4),d.compose(v,4))
        e=Composer(42,self.programs,120)
        self.assertNotEqual(Composer(42,self.programs,120).compose(v,4),
                            e.compose(Intent(120,.9,density=.9,flow=.2),4))

    def test_harmonic_continuity_independent_of_proposal_arrival(self):
        a=Composer(42,self.programs,120);b=Composer(42,self.programs,120)
        v=Intent(120,.7,density=.7)
        proposal=[Event(0,.2,72,40),Event(.5,.2,76,40),Event(1,.2,74,40)]
        for i in range(12):
            x=a.compose(v,1);y=b.compose(v,1,proposal if i%2 else ())
            self.assertEqual([n for n in x if n.program in self.programs[1:3]],
                             [n for n in y if n.program in self.programs[1:3]])
            self.assertEqual(a.last_harmony,b.last_harmony)
    def test_multibar_phrase_has_no_cross_bar_lead_overlap(self):
        c=Composer(42,self.programs,120)
        notes=c.compose(Intent(120,.9,density=.9),4)
        self.assertTrue(all(0<=n.start<n.end<=8+1e-9 for n in notes))
        leads=[n for n in notes if n.program==40]
        self.assertTrue(all(x.end<=y.start+1e-9 for x,y in zip(leads,leads[1:])))
    def test_early_phrase_scheduling(self):
        from live_plan import Planner
        p=Planner();p.begin(10)
        self.assertIsNone(p.take(9.75,Intent(),lambda *_:[]))
        self.assertEqual(p.take(9.75,Intent(),lambda *_:[],lookahead=.30).origin,10)
