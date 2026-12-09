import unittest
from dataclasses import replace
from events import Event
from live_controls import Controller,Intent
from live_plan import Planner
from live_audio import Scheduler


class ControlTests(unittest.TestCase):
    def test_count_in_silent_until_next_beat(self):
        c=Controller()
        c.update(0,True,True)
        c.update(.5,True,True)
        self.assertEqual(c.state,"ARMED")
        for t in (1,1.5,2,2.5):
            self.assertIsNone(c.hit(t,"right"))
        self.assertEqual(c.state,"SCHEDULED")
        self.assertAlmostEqual(c.intent.bpm,120.)
        self.assertFalse(c.tick(2.99))
        self.assertTrue(c.tick(3.))
        self.assertEqual(c.hit(3.1,"right"),"kick")

    def test_single_conductor_cue(self):
        c=Controller(100)
        c.arm(1)
        self.assertTrue(c.cue(1.4,"left"))
        self.assertTrue(c.tick(1.4))
        self.assertEqual(c.intent.bpm,100)

    def test_loss_does_not_cancel_committed_count(self):
        c=Controller()
        c.arm(1)
        for t in (1,1.5,2,2.5):
            c.hit(t,"right")
        c.update(2.8,False)
        self.assertEqual(c.state,"SCHEDULED")
        self.assertTrue(c.tick(3.))

    def test_conducting_does_not_trigger_drums(self):
        c=Controller(100,tempo_dynamic=True)
        c.arm(1)
        c.cue(1.4,"left")
        c.tick(1.4)
        c.set_mode("conduct")
        for t in (2,2.5,3,3.5):
            self.assertEqual(c.hit(t,"right"),"beat")
        self.assertGreater(c.intent.bpm,100)
        self.assertEqual(c.hit(4,"left"),"snare")

    def test_manual_expression_survives_no_motion(self):
        c=Controller()
        c.arm(1); c.cue(1.4,"left"); c.tick(1.4)
        c.intent=replace(c.intent,energy=.9)
        c.update(2.,True)
        self.assertEqual(c.intent.energy,.9)

    def test_auto_gate(self):
        c=Controller()
        c.arm(1); c.cue(1.4,"left"); c.tick(1.4)
        c.update(2,True,gate=True)
        self.assertFalse(c.conducting)
        c.update(2.4,True,gate=True)
        self.assertTrue(c.conducting)
        c.update(2.5,True,gate=False)
        self.assertFalse(c.conducting)


def fallback(intent,bars):
    return [Event(0,.2,60,0,72)]


class PlannerTests(unittest.TestCase):
    def test_start_and_late_model(self):
        p=Planner()
        intent=Intent(120)
        p.begin(10)
        self.assertFalse(p.due(9.8))
        req=p.request(intent)
        first=p.take(9.95,intent,fallback)
        self.assertEqual((first.source,first.origin),("fallback",10))
        self.assertTrue(p.complete(req,[Event(.5,.25,64,0)]))
        second=p.take(11.95,intent,fallback)
        self.assertEqual((second.source,second.origin),("model",12))
        self.assertEqual(second.notes[0].pitch,64)

    def test_reset_rejects_worker_result(self):
        p=Planner()
        p.begin(1)
        req=p.request(Intent())
        p.reset()
        self.assertFalse(p.complete(req,[Event(0,.2,60,0)]))

    def test_wrong_profile_discards(self):
        p=Planner()
        p.begin(10)
        req=p.request(Intent(120,.1))
        p.complete(req,[Event(0,.2,60,0)])
        self.assertEqual(p.take(10,Intent(120,.9),fallback).source,"fallback")
        self.assertEqual(p.discarded,1)

    def test_user_hit_kept_and_no_model_drums(self):
        p=Planner()
        intent=Intent(120)
        p.begin(10)
        p.take(10,intent,fallback)
        p.direct_hit(11.,38,101)
        p.take(12,intent,fallback)
        req=p.request(intent)
        self.assertTrue(any(n.locked and n.pitch==38 and n.start==1 for n in req.history))
        self.assertFalse(p.complete(req,[Event(0,.1,36,128)]))

    def test_long_context_bounded(self):
        p=Planner(4)
        intent=Intent(43)
        p.begin(10)
        p.take(10,intent,fallback)
        p.take(p.boundary,intent,fallback)
        req=p.request(intent)
        self.assertLessEqual(req.history_seconds,6)
        self.assertLessEqual(req.history_seconds+req.seconds,30)


class FakeSynth:
    def __init__(self): self.calls=[]
    def noteon(self,*args): self.calls.append(("on",*args))
    def noteoff(self,*args): self.calls.append(("off",*args))
    def all_sounds_off(self,*args): self.calls.append(("reset",*args))
    def get_samples(self,frames): return frames


class AudioTests(unittest.TestCase):
    def test_sample_boundary_and_no_early_note(self):
        s=Scheduler(1000,[0])
        f=FakeSynth()
        s.note(10.005,.004,60,0,90)
        blocks=[]
        s.block(10,12,f,lambda a,b,x:blocks.append((a,b,x)))
        self.assertEqual(blocks,[(0,5,5),(5,9,4),(9,12,3)])
        self.assertEqual(f.calls,[("on",0,60,90),("off",0,60)])

    def test_direct_immediate(self):
        s=Scheduler(1000,[0])
        f=FakeSynth()
        s.note(None,.12,36,128,100)
        s.block(10,10,f,lambda *_:None)
        self.assertEqual(f.calls,[("on",9,36,100)])
        self.assertEqual(s.late,0)

    def test_reset_cancels_future_notes(self):
        s=Scheduler(1000,[0])
        f=FakeSynth()
        s.note(11,.2,60,0,90)
        s.block(10,10,f,lambda *_:None)
        s.reset()
        s.block(11,300,f,lambda *_:None)
        self.assertFalse(any(c[0]=="on" for c in f.calls))

    def test_retrigger_does_not_stop_new_note(self):
        s=Scheduler(1000,[0])
        f=FakeSynth()
        s.note(10,.1,60,0,90)
        s.note(10.05,.2,60,0,90)
        s.block(10,300,f,lambda *_:None)
        self.assertEqual([c[0] for c in f.calls],["on","off","on","off"])


if __name__=="__main__":
    unittest.main()
