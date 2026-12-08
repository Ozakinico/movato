import unittest
from ensembles import select_programs,melody_pitch
from live_controls import Controller,Intent
from live_plan import Planner
from events import Event

class EnsembleTests(unittest.TestCase):
    def test_presets(self):
        self.assertEqual(len(select_programs("compact")),3)
        self.assertEqual(len(select_programs("orchestral")),8)

    def test_reject_duplicate_and_direct_collision(self):
        with self.assertRaises(ValueError): select_programs(custom=[0,32,0])
        with self.assertRaises(ValueError): select_programs(direct=0)
        self.assertEqual(select_programs(direct=73),(0,32,24))

    def test_chromatic_pitch(self):
        self.assertEqual([melody_pitch(x) for x in (0,.5,1)],[60,72,84])
        self.assertEqual(melody_pitch(2,48,88),88)

    def test_direct_melody_mode(self):
        c=Controller()
        c.arm(1);c.cue(1.1,"left");c.tick(1.1)
        c.set_mode("melody")
        self.assertEqual(c.hit(2,"right"),"melody")
        self.assertEqual(c.hit(2,"left"),"snare")

    def test_direct_melody_context(self):
        p=Planner();v=Intent(120)
        p.begin(10)
        fallback=lambda *_:[Event(0,.2,60,0)]
        p.take(10,v,fallback)
        p.direct_hit(11.,72,100,73,.25)
        p.take(12,v,fallback)
        req=p.request(v)
        self.assertTrue(any(n.locked and n.program==73 and n.pitch==72 for n in req.history))
