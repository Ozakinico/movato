import unittest
from transport import Warp,ConductorClock
from live_plan import Planner
from live_controls import Intent
from live_audio import Scheduler
from events import Event
from test_live import FakeSynth

class TransportTests(unittest.TestCase):
    def test_bounded_phase_follow(self):
        c=ConductorClock()
        grid=[10+i*.5 for i in range(10)]
        self.assertIsNone(c.tap(10,grid))
        self.assertIsNone(c.tap(10.45,grid))
        w=c.tap(10.9,grid)
        self.assertIsNotNone(w)
        self.assertLess(w.ratio,1)
        self.assertGreaterEqual(w.ratio,.88)
        self.assertEqual(w(10.9),10.9)
    def test_reject_gap(self):
        c=ConductorClock()
        g=[i*.5 for i in range(20)]
        c.tap(1,g); c.tap(1.5,g)
        self.assertIsNone(c.tap(4,g))
        self.assertIsNone(c.period)
    def test_planner_warp_preserves_past_direct(self):
        p=Planner();p.begin(10)
        p.take(10,Intent(120),lambda *_:[Event(.2,.1,60,0),Event(1.5,.2,64,0)])
        p.direct_hit(10.4,36,100)
        p.retime(Warp(10.5,.9))
        self.assertAlmostEqual(p.boundary,11.85)
        self.assertAlmostEqual(p.current.notes[0].start,.2)
        self.assertAlmostEqual(p.current.notes[1].start,1.4)
        self.assertEqual(p.direct[0].start,10.4)
        self.assertAlmostEqual(p.beat_grid()[-1],p.boundary)
    def test_audio_retime_does_not_move_direct_release(self):
        s=Scheduler(1000,[0]);f=FakeSynth()
        s.note(None,.2,36,128,90)
        s.note(10.5,.2,60,0,90)
        s.block(10,10,f,lambda *_:None)
        s.retime(10.1,.9)
        s.block(10.01,200,f,lambda *_:None)
        self.assertIn(("off",9,36),f.calls)
        self.assertFalse(any(c[:3]==("on",0,60) for c in f.calls))
        s.block(10.21,260,f,lambda *_:None)
        self.assertIn(("on",0,60,90),f.calls)
    def test_release_cancels_warped_events(self):
        s=Scheduler(1000,[0]);f=FakeSynth()
        s.note(10.5,.2,60,0,90)
        s.retime(10.1,1.1);s.release()
        s.block(10,1000,f,lambda *_:None)
        self.assertEqual(f.calls,[])
