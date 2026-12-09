import unittest
from calibration import Calibration,conduct_gate
from motion_expression import Sample
from harmony_plan import plan_harmony
from live_controls import Intent
from events import Event

class CalibrationHarmonyTests(unittest.TestCase):
    def test_calibration_needs_enough_samples(self):
        c=Calibration();c.begin(0)
        self.assertEqual(c.update(3,None),(False,1.))
        c.begin(0)
        for i in range(80): c.update(i*.035,Sample((-1.,0),(1.,0)))
        success,gain=c.update(3.1,Sample((-1.,0),(1.,0)))
        self.assertTrue(success);self.assertAlmostEqual(gain,1.5)
    def test_occlusion_does_not_change_conduct_role(self):
        self.assertTrue(conduct_gate(False,False,True))
        self.assertFalse(conduct_gate(True,False,True))
        self.assertFalse(conduct_gate(False,False,False))
    def test_unknown_key_has_no_plan(self):
        self.assertEqual(plan_harmony(None,(),(),Intent(),2.,(0,32,24)),())
    def test_bounded_diatonic_horizon(self):
        v=Intent(120)
        chords=plan_harmony((2,'minor'),[Event(0,.4,50,32)],(),v,8.,(0,32,24))
        self.assertEqual(len(chords),8)
        self.assertTrue(all(set(chord)<={2,4,5,7,9,10,0} for chord in chords))
