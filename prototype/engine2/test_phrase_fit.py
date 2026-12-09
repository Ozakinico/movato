import unittest
from events import Event
from performance import fit_phrase

class PhraseFitTests(unittest.TestCase):
    def test_generated_tails_and_late_notes(self):
        result=fit_phrase([Event(.9,.2,60,0),Event(1.01,.1,64,0)],1.)
        self.assertEqual(len(result),1)
        self.assertAlmostEqual(result[0].end,1.)
    def test_locked_not_changed(self):
        n=Event(.1,.3,60,0,90,True)
        self.assertEqual(fit_phrase([n],1.),[n])
        with self.assertRaises(ValueError):
            fit_phrase([Event(.9,.2,60,0,90,True)],1.)
