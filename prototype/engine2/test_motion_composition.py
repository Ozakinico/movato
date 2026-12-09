import unittest
from motion import Hand,associate,Euro,EndingGesture
from composition import Director,weave_theme
from events import Event
from live_controls import Intent
from live_audio import Scheduler
from test_live import FakeSynth

class MotionTests(unittest.TestCase):
    def test_association(self):
        a=Hand((.2,.4),(.2,.3),1,0)
        b=Hand((.8,.4),(.8,.3),1,0)
        self.assertEqual(associate({"left":a.wrist,"right":b.wrist},[b,a],.5),{"left":a,"right":b})
        self.assertEqual(associate({"left":(.5,.4),"right":(.5,.4)},[a,b],.5),{})
    def test_filter_gap(self):
        f=Euro()
        f.update(1.,0.)
        self.assertGreater(f.update(1.03,1.),0.)
        self.assertEqual(f.update(2.,.7),.7)
    def test_prepare_then_cut(self):
        g=EndingGesture()
        for t in (0,.1,.2,.3):
            self.assertEqual(g.update(t,True,1.2,.95,.95),())
        self.assertEqual(g.update(.4,True,.7,.6,.6),("prepare",))
        self.assertEqual(g.update(.5,True,.6,.1,.1),())
        self.assertEqual(g.update(.58,True,.6,.1,.1),("cutoff",))
    def test_loss_never_cuts(self):
        g=EndingGesture()
        for t in (0,.1,.2,.3):
            g.update(t,True,1.2,.9,.9)
        g.update(.4,True,.7,.6,.6)
        self.assertEqual(g.update(.5,False,.6,.1,.1),("cancel",))
    def test_fists_alone(self):
        g=EndingGesture()
        for t in (0,.1,.2,.3,.4):
            self.assertEqual(g.update(t,True,.7,.1,.1),())
class DirectorTests(unittest.TestCase):
    def test_unbounded_duration_bounded_memory(self):
        d=Director((0,32,24))
        v=Intent(120)
        notes=[Event(i*.4,.3,p,0,80) for i,p in enumerate((60,64,67,65))]
        for i in range(500):
            d.observe(notes,v)
        self.assertEqual(d.bars,500)
        self.assertEqual(len(d.hist),12)
        theme=d.recall(v,2.)
        self.assertEqual([n.pitch for n in theme],[60,64,67,65])
        d.returned()
        self.assertEqual(d.recall(v,2.),())
    def test_close_without_theme(self):
        d=Director((0,32,24))
        self.assertEqual(d.close_notes(Intent()),())
        d.observe([Event(0,.5,66,0)],Intent())
        self.assertTrue(all(n.pitch%12==6 for n in d.close_notes(Intent())))
    def test_weave(self):
        theme=[Event(0,.3,60,0)]
        out=weave_theme([Event(0,.3,60,0),Event(0,.3,48,32)],theme,"balanced")
        self.assertEqual(sum(n.pitch==60 for n in out),1)
        self.assertFalse(any(n.locked for n in out))
class ReleaseTests(unittest.TestCase):
    def test_release_cancels_future_and_keeps_tail(self):
        s=Scheduler(1000,[0])
        f=FakeSynth()
        s.note(10,2,60,0,80)
        s.note(11,1,62,0,80)
        s.block(10,10,f,lambda *_:None)
        s.release()
        s.block(10.01,1500,f,lambda *_:None)
        self.assertEqual(f.calls,[("on",0,60,80),("off",0,60)])

    def test_transition_preserves_before_beat_and_cancels_after(self):
        s=Scheduler(1000,[0])
        f=FakeSynth()
        s.note(10,2,60,0,80)
        s.note(10.1,.05,62,0,80)
        s.note(10.4,.2,64,0,80)
        s.block(10,10,f,lambda *_:None)
        s.transition(10.25)
        s.note(10.25,.5,67,0,80)
        s.block(10.01,800,f,lambda *_:None)
        self.assertEqual([c[2] for c in f.calls if c[0]=="on"],[60,62,67])
        self.assertIn(("off",0,60),f.calls)
    def test_quick_cut_cancels_landing(self):
        s=Scheduler(1000,[0])
        f=FakeSynth()
        s.note(10,2,60,0,80)
        s.block(10,10,f,lambda *_:None)
        s.transition(10.5)
        s.note(10.5,1,67,0,80)
        s.release()
        s.block(10.01,1000,f,lambda *_:None)
        self.assertEqual(f.calls,[("on",0,60,80),("off",0,60)])
