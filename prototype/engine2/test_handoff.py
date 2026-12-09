import unittest
from composition import Director
from live_controls import Intent
from events import Event
from orchestration import orchestrate

class HandoffTests(unittest.TestCase):
    def test_later_motif_handoff_preserves_contour(self):
        d=Director((40,43,48,73));v=Intent(120,.6)
        notes=[Event(i*.3,.25,p,40,80) for i,p in enumerate((64,67,65,69))]
        for _ in range(12): d.observe(notes,v)
        original=d.recall(v,2.)
        self.assertTrue(original)
        d.theme_index=2
        handoff=d.recall(v,2.)
        self.assertTrue(all(n.program==73 for n in handoff))
        self.assertEqual([b.pitch-a.pitch for a,b in zip(original,original[1:])],
                         [b.pitch-a.pitch for a,b in zip(handoff,handoff[1:])])
        generated=[Event(0,.5,60,40,80),Event(0,.5,43,43,80)]
        out=orchestrate(generated,d.programs,v,theme=handoff,seconds=2.)
        self.assertTrue(all(n in out for n in handoff))
        self.assertFalse(any(n.program==40 and n.start==0 for n in out))
