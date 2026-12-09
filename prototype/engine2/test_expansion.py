import unittest
from dataclasses import replace
from events import Event
from motif import choose_fragment
from colors import add_colors
from live_controls import Intent
from motion_expression import Sample,ExpressionReader,IntentFollower
from orchestration import orchestrate

class ExpansionTests(unittest.TestCase):
    def test_single_hand_keeps_spread_dependent_energy(self):
        r=ExpressionReader(); follower=IntentFollower(); v=Intent(120,.8)
        for i in range(30):
            t=i*.04
            feat=r.update(t,Sample(None,(.9,-.2+i*.02)))
            v=follower.update(t,v,feat)
        self.assertIsNotNone(feat)
        self.assertIsNone(feat.spread)
        self.assertEqual(v.energy,.8)
        self.assertIsNone(r.update(1.2,Sample((-.9,.1),(.9,.1))))
    def test_select_coherent_fragment(self):
        seq=[Event(i*.25,.2,p,0) for i,p in enumerate((30,90,31,60,62,64,65))]
        chosen=choose_fragment(seq,.5)
        self.assertEqual([n.pitch for n in chosen],[60,62,64,65])
    def test_colors_are_optional_and_harmonic(self):
        notes=[Event(0,2,48,43),Event(0,2,64,48),Event(0,.25,72,40)]
        programs=(40,43,48,73,60)
        self.assertEqual(add_colors(notes,programs,Intent(120,.2),2),notes)
        v=replace(Intent(120,.9),density=.9)
        out=add_colors(notes,programs,v,2)
        self.assertGreater(len(out),len(notes))
        self.assertTrue(all(n.pitch%12 in (0,4) for n in out[len(notes):]))
        self.assertTrue(all(n.program in programs for n in orchestrate(out,programs,v)))
