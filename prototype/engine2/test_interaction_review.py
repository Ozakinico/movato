import unittest
from motion import PinchGate
from live_controls import Controller
import test_session
from events import Event

class InteractionTests(unittest.TestCase):
    def test_pinch_gate_hysteresis_and_loss(self):
        g=PinchGate()
        self.assertFalse(g.update(0,.9))
        self.assertFalse(g.update(.1,.9))
        self.assertTrue(g.update(.16,.9))
        self.assertTrue(g.update(.20,.6))
        self.assertFalse(g.update(.24,.4))
        self.assertFalse(g.update(.30,None))
    def test_explicit_modes_override_auto_gate(self):
        c=Controller();c.arm(0);c.cue(.1,"left");c.tick(.1)
        self.assertEqual(c.hit(.2,"right",True),"melody")
        c.set_mode("drums")
        self.assertEqual(c.hit(.3,"right",True),"kick")
        c.set_mode("conduct")
        self.assertEqual(c.hit(.4,"right",True),"beat")

class BoundaryTests(unittest.TestCase):
    def test_ending_does_not_learn_cancelled_future_phrase(self):
        t=test_session.SessionTests();t.setUp()
        t.p.take(11.95,t.c.intent,lambda *_:[Event(0,.5,99,0)],t.d)
        t.s.prepare(11.96)
        t.s.cancel(12.2)
        self.assertFalse(any(n.pitch==99 for n in t.p.history))
        self.assertLessEqual(t.d.bars,1)
