import unittest
from session import Session
from composition import Director
from live_controls import Controller,Intent
from live_plan import Planner
from playing import ExpressionThrottle
from motion import EndingGesture
from events import Event

class Audio:
    def __init__(self): self.calls=[]
    def transition(self,t): self.calls.append(("transition",t))
    def schedule(self,t,n,style): self.calls.append(("note",t,n))
    def release(self): self.calls.append(("release",))
    def reset(self): self.calls.append(("reset",))

class SessionTests(unittest.TestCase):
    def setUp(self):
        self.c=Controller(120)
        self.c.arm(9);self.c.cue(10,"left");self.c.tick(10)
        self.p=Planner()
        self.d=Director((0,32,24))
        self.a=Audio()
        self.s=Session(self.c,self.p,self.d,ExpressionThrottle(),EndingGesture(),self.a,{})
        self.p.begin(10)
        self.p.take(10,self.c.intent,lambda *_:[Event(0,.3,60,0),Event(.5,.3,64,0),Event(1,.3,67,0),Event(1.5,.3,90,0)])
    def test_future_excluded(self):
        self.assertEqual([n.pitch for n in self.p.material_until(10.6)],[60,64])
        self.assertIsNone(self.d.theme)
    def test_early_cut(self):
        self.s.prepare(10.2)
        self.assertEqual(self.s.landing,10.5)
        self.assertEqual(self.c.state,"ENDING")
        self.s.cutoff(10.3)
        self.assertEqual(self.c.state,"RELEASING")
        self.assertIsNone(self.p.boundary)
        self.s.tick(12.)
        self.assertEqual(self.c.state,"STANDBY")
        self.assertTrue(self.s.rearm_block)
    def test_cancel_keeps_played_context(self):
        self.p.direct_hit(10.1,38,90)
        self.s.prepare(10.6)
        self.s.cancel(10.8)
        self.assertEqual(self.c.state,"PERFORMING")
        req=self.p.request(self.c.intent)
        self.assertTrue(any(n.pitch==38 for n in req.history))
        self.assertFalse(any(n.pitch==90 for n in req.history))
    def test_timeout_resumes_not_ends(self):
        self.s.prepare(10.2)
        self.s.tick(14)
        self.assertEqual(self.c.state,"PERFORMING")
    def test_stale_model_invalidated(self):
        req=self.p.request(self.c.intent)
        self.s.prepare(10.2)
        self.assertFalse(self.p.complete(req,[Event(0,.3,60,0)]))
    def test_commit_prior_once(self):
        self.p.commit_until(12,self.d)
        self.p.commit_until(12,self.d)
        self.assertEqual(self.d.bars,1)
        self.assertIsNotNone(self.d.theme)
    def test_no_automatic_ending(self):
        for i in range(500):
            self.s.tick(10+i)
        self.assertEqual(self.c.state,"PERFORMING")

    def test_lookahead_does_not_commit_future(self):
        self.p.take(11.95,self.c.intent,lambda *_:[Event(0,.3,99,0)],self.d)
        self.assertEqual(self.d.bars,0)
        self.assertEqual(self.p.active_at(11.99).origin,10)
        self.p.direct_hit(11.98,38,100)
        self.p.advance(12,self.d)
        self.assertEqual(self.d.bars,1)
        self.assertTrue(any(n.pitch==38 for n in self.p.history))
        self.assertFalse(any(n.pitch==99 for n in self.p.history))
    def test_short_performance_cadence_not_fixed_key(self):
        self.s.prepare(10.1)
        self.assertTrue(self.s.landing_notes)
        self.assertEqual({x.note.pitch%12 for x in self.s.landing_notes},{0})
    def test_cancel_after_landing_retains_direct(self):
        self.p.direct_hit(10.1,38,90)
        self.s.prepare(10.2)
        self.s.cancel(10.8)
        req=self.p.request(self.c.intent)
        self.assertTrue(any(n.pitch==38 and n.locked for n in req.history))
