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
        # A gap clears the tap evidence, not the established musical clock.
        self.assertAlmostEqual(c.period,.5)
        self.assertEqual(c.assist.gaps,[])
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

class AssistTests(unittest.TestCase):
    def test_noisy_beginner_preserves_pulse(self):
        from transport import TempoAssist
        c=TempoAssist();bpm=120.;t=0.;c.tap(t,bpm)
        for gap in [.44,.56,.47,.53,.42,.58,.5,1.,.48,.52]*10:
            t+=gap;bpm=c.tap(t,bpm)
        self.assertEqual(bpm,120.)
        self.assertEqual(c.state(t+10,bpm),"holding")
    def test_clear_speed_change_and_holdover(self):
        from transport import TempoAssist
        c=TempoAssist();bpm=100.;t=0.;c.tap(t,bpm)
        for gap in [.60,.59,.61,.50,.49,.48,.48,.48,.48,.48]:
            t+=gap;bpm=c.tap(t,bpm)
        self.assertGreater(bpm,115)
        saved=bpm
        t+=8
        self.assertEqual(c.tap(t,bpm),saved)
        self.assertEqual(c.state(t+5,saved),"holding")
    def test_clear_slowing(self):
        from transport import TempoAssist
        c=TempoAssist();bpm=120.;t=0.;c.tap(t,bpm)
        for gap in [.60,.61,.62,.62,.62,.62,.62]:
            t+=gap;bpm=c.tap(t,bpm)
        self.assertLess(bpm,105)
        self.assertGreater(bpm,90)
    def test_stray_double_tap(self):
        from transport import TempoAssist
        c=TempoAssist();c.tap(0,120)
        self.assertEqual(c.tap(.25,120),120)
        self.assertEqual(c.tap(.5,120),120)
        self.assertEqual(c.tap(1.,120),120)
    def test_controller_maintains_without_taps(self):
        from live_controls import Controller
        c=Controller(120);c.arm(0);c.cue(.1,"left");c.tick(.1)
        c.set_mode("conduct")
        for t in (.5,1,1.5,2):c.hit(t,"right")
        for t in (3,4,6,20):c.update(t,False)
        self.assertEqual(c.intent.bpm,120)
        self.assertEqual(c.state,"PERFORMING")
    def test_no_warp_for_matched_target(self):
        c=ConductorClock()
        for t in (10.01,10.6,10.98,11.51):
            self.assertIsNone(c.tap(t,[10+i*.5 for i in range(10)],120))


class PhaseAssistTests(unittest.TestCase):
    def test_consistent_offset_small_finite_correction(self):
        c=ConductorClock();g=[10+i*.5 for i in range(20)]
        self.assertIsNone(c.tap(10.1,g,120))
        self.assertIsNone(c.tap(10.6,g,120))
        w=c.tap(11.1,g,120)
        self.assertIsNotNone(w)
        self.assertEqual(w.ratio,1.)
        self.assertGreater(w.phase_shift,0)
        self.assertLessEqual(w.phase_shift,.02)
        self.assertAlmostEqual(w(15.5)-w(15.),.5)
    def test_stable_target_ignores_short_last_interval(self):
        c=ConductorClock()
        c.tap(10,[10,10.5,11.,11.5],120)
        self.assertIsNone(c.tap(10.5,[10,10.5,11.,11.45],120))
    def test_phase_warp_same_in_scheduler(self):
        s=Scheduler(1000,[0]);f=FakeSynth()
        s.note(11,.1,60,0,90)
        w=Warp(10.,1.,.02,1.)
        s.retime(w.anchor,w.ratio,w.phase_shift,w.horizon)
        s.block(10,1010,f,lambda *_:None)
        self.assertEqual(f.calls,[])
        s.block(11.01,150,f,lambda *_:None)
        self.assertEqual(f.calls,[("on",0,60,90),("off",0,60)])
