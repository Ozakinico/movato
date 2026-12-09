import unittest
from dataclasses import replace
from live_controls import Controller,Intent
from live_plan import Planner
from live_audio import Scheduler
from events import Event
from rhythm import next_slot,align_generated,accompaniment,phrase_slots,merge_history,beat_indicator
from test_live import FakeSynth
from recording import Recorder

class RhythmTests(unittest.TestCase):
    def phrase(self):
        p=Planner();p.begin(10)
        ph=p.take(10,Intent(120),lambda *_:[Event(.17,.2,60,0)])
        return p,ph
    def test_fixed_default_and_integer_count(self):
        c=Controller();c.arm(0)
        for t in (0,.51,1.02,1.53):c.hit(t,'right')
        self.assertIs(type(c.intent.bpm),int)
        self.assertEqual(c.intent.bpm,118)
        self.assertAlmostEqual(c.deadline,1.53+60/118)
        c.tick(c.deadline);c.set_mode('conduct')
        for t in (3,3.4,3.8,4.2,4.6,5):c.hit(t,'right')
        self.assertEqual(c.intent.bpm,118)
    def test_manual_next_slot(self):
        p,ph=self.phrase()
        self.assertAlmostEqual(next_slot((ph,),10.06),10.125)
        self.assertAlmostEqual(next_slot((ph,),11.99),12.125)
    def test_auto_and_model_share_grid(self):
        _,ph=self.phrase()
        grid=phrase_slots(ph)
        notes=align_generated(ph.notes,ph)
        self.assertAlmostEqual(notes[0].start,.125)
        drums=accompaniment(ph)
        self.assertEqual([n.start for n in drums if n.pitch==36],[0.,1.])
        self.assertEqual([n.start for n in drums if n.pitch==38],[.5,1.5])
        self.assertTrue(all(ph.origin+n.start in grid for n in drums))
        self.assertEqual(beat_indicator(ph,10.75),(1,.5))
    def test_merge_history_keeps_user(self):
        a=Event(.5,.1,38,128,60);b=replace(a,velocity=100,locked=True)
        self.assertEqual(merge_history((a,),(b,)),(b,))
    def test_scheduler_merge_both_orders(self):
        for manual_first in (False,True):
            r=Recorder();s=Scheduler(1000,[0],r);f=FakeSynth()
            if manual_first:s.note(10.5,.1,38,128,100,user=True)
            s.note(10.5,.1,38,128,60)
            if not manual_first:s.note(10.5,.1,38,128,100,user=True)
            s.block(10,1000,f,lambda *_:None);r.drain()
            self.assertEqual(f.calls,[('on',9,38,100),('off',9,38)])
            self.assertTrue(r.notes[0].locked)
    def test_quantized_drum_follows_warp_and_cutoff(self):
        from transport import Warp
        p,ph=self.phrase();p.direct_hit(11,36,90,quantized=True)
        p.retime(Warp(10.5,1.1))
        self.assertAlmostEqual(p.direct[0].start,11.05)
        s=Scheduler(1000,[0]);f=FakeSynth()
        s.note(11,.1,36,128,90,user=True);s.release()
        s.block(10,2000,f,lambda *_:None)
        self.assertEqual(f.calls,[])

    def test_fixed_auto_gate_does_not_steal_kick(self):
        c=Controller(120)
        c.arm(0);c.cue(.1,'left');c.tick(.1)
        c.update(1.,True,gate=True);c.update(1.4,True,gate=True)
        self.assertEqual(c.hit(1.5,'right'),'kick')
        c.tempo_dynamic=True
        self.assertEqual(c.hit(1.6,'right'),'beat')
    def test_default_live_four_count_can_disable_left_shortcut(self):
        c=Controller(120,allow_left_cue=False);c.arm(0)
        self.assertFalse(c.cue(.2,'left'))
        self.assertEqual(c.state,'ARMED')
        for t in (.5,1.,1.5,2.):c.hit(t,'right')
        self.assertEqual(c.state,'SCHEDULED')
    def test_future_grid_respects_output_lead(self):
        _,ph=self.phrase()
        self.assertAlmostEqual(next_slot((ph,),10.06,lead=.10),10.25)
        self.assertAlmostEqual(next_slot((ph,),11.99,lead=.035,future_intent=Intent(100)),12.15)
