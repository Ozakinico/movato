import unittest
from live_audio import Scheduler
from test_live import FakeSynth
from live_plan import Planner
from live_controls import Intent
from events import Event
from transport import PauseShift,FermataGesture

class FermataTests(unittest.TestCase):
    def test_hold_sustains_and_shifts_future_not_direct(self):
        s=Scheduler(1000,[0]);f=FakeSynth()
        s.note(10,.8,60,0,90)
        s.note(11,.3,64,0,80)
        s.block(10,100,f,lambda *_:None)
        s.hold(10.2)
        s.note(None,.1,36,128,100)
        s.block(10.1,1900,f,lambda *_:None)
        self.assertEqual(f.calls,[("on",0,60,90),("on",9,36,100),("off",9,36)])
        s.unhold(2.)
        s.block(12.,1500,f,lambda *_:None)
        self.assertEqual(f.calls[3:],[("off",0,60),("on",0,64,80),("off",0,64)])
    def test_cutoff_clears_held_notes(self):
        s=Scheduler(1000,[0]);f=FakeSynth()
        s.note(10,.5,60,0,90);s.note(11,.5,64,0,90)
        s.block(10,100,f,lambda *_:None)
        s.hold(10.2);s.block(10.1,1000,f,lambda *_:None)
        s.release();s.unhold(1.)
        s.block(11.1,3000,f,lambda *_:None)
        self.assertEqual(f.calls,[("on",0,60,90),("off",0,60)])
    def test_planner_freezes_then_resumes(self):
        p=Planner();p.begin(10)
        p.take(10,Intent(120),lambda *_:[Event(0,.8,60,0),Event(1,.3,64,0)])
        p.pause()
        self.assertFalse(p.due(20))
        self.assertIsNone(p.request(Intent(120)))
        p.unpause(PauseShift(10.2,5.))
        self.assertAlmostEqual(p.boundary,17.)
        self.assertAlmostEqual(p.current.notes[0].duration,5.8)
        self.assertAlmostEqual(p.current.notes[1].start,6.)
    def test_gesture_loss_is_not_release(self):
        g=FermataGesture()
        self.assertIsNone(g.update(0,.9,.9))
        self.assertIsNone(g.update(.3,.9,.9))
        self.assertEqual(g.update(.5,.9,.9),"hold")
        self.assertIsNone(g.update(1.,None,None))
        self.assertTrue(g.active)
        self.assertIsNone(g.update(2.,.1,.9))
        self.assertEqual(g.update(2.2,.1,.9),"resume")
    def test_still_open_hands_do_not_hold(self):
        g=FermataGesture()
        for i in range(100): self.assertIsNone(g.update(i*.04,.1,.9))
