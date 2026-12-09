import unittest
from events import Event
from live_controls import Intent
from orchestration import orchestrate,voice_role
from arrangement import peak_during

class OrchestrationTests(unittest.TestCase):
    def test_direct_and_theme_protected(self):
        direct=Event(.1,.4,66,73,100,True)
        theme=Event(0,.4,61,40,82)
        out=orchestrate([direct,theme,Event(0,.5,61,40)],(40,43,48),Intent(),theme=(theme,))
        self.assertIn(direct,out)
        self.assertIn(theme,out)
        self.assertEqual(len([n for n in out if n.program==40]),1)

    def test_roles_and_range(self):
        out=orchestrate([Event(0,.5,26,40),Event(0,.5,90,43),Event(0,.5,64,48)],(40,43,48),Intent())
        self.assertTrue(any(n.program==40 and 55<=n.pitch<=93 and n.pitch%12==26%12 for n in out))
        self.assertTrue(all(28<=n.pitch<=60 for n in out if n.program==43))
        self.assertEqual(voice_role(43,(40,43,48)),"bass")

    def test_monophonic_lead_and_no_artificial_doubling(self):
        notes=[Event(0,.5,60,0),Event(0,.5,67,0),Event(.6,.3,64,0)]
        out=orchestrate(notes,(0,32,24),Intent())
        self.assertEqual(len(out),2)
        self.assertTrue(all(n.program==0 for n in out))

    def test_boundary_and_empty(self):
        self.assertEqual(orchestrate([], (0,32,24),Intent()),[])
        out=orchestrate([Event(.9,1,60,0),Event(1.1,.2,64,0)],(0,32,24),Intent(),seconds=1.)
        self.assertEqual(len(out),1)
        self.assertAlmostEqual(out[0].end,1.)

    def test_quiet_colors_leave_room(self):
        notes=[Event(0,.5,72,40),Event(0,.4,75,73),Event(.6,.3,76,73)]
        out=orchestrate(notes,(40,43,48,73),Intent(120,.1))
        self.assertFalse(any(n.program==73 and n.start==0 for n in out))
        self.assertTrue(any(n.program==73 and n.start==.6 for n in out))
