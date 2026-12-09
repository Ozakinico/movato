import unittest
from types import SimpleNamespace as S
from startup import CountStroke,ready_pose,guide_radius,body_geometry
from live_controls import Controller

class StartupTests(unittest.TestCase):
    def test_slow_small_strokes(self):
        d=CountStroke()
        hits=[]
        for i,y in enumerate([-.20,-.10,0,.09,.12,.09,0,-.15]*4):
            if d.update(i*.07,(.65,y)):hits.append(i)
        self.assertEqual(len(hits),4)

    def test_tracking_loss_never_creates_tap(self):
        d=CountStroke()
        d.update(0,(.65,-.2))
        d.update(.1,None)
        self.assertFalse(d.update(.2,(.65,.15)))
        self.assertFalse(d.update(.3,(.65,-.2)))
        self.assertTrue(d.update(.4,(.65,.15)))

    def test_count_does_not_require_other_hand(self):
        c=Controller(allow_left_cue=False);c.arm(0)
        for t in (1,1.5,2,2.5):
            c.update(t,True,False)
            c.cue(t)
        self.assertEqual(c.state,'SCHEDULED')

    def test_uneven_four_taps(self):
        c=Controller();c.arm(0)
        for t in (1,1.4,2.4,2.95):c.cue(t)
        self.assertEqual(c.state,'SCHEDULED')
        self.assertEqual(c.intent.bpm,109)

    def test_brief_loss_and_longer_count_pause(self):
        c=Controller();c.arm(0);c.cue(1)
        c.update(1.1,False);c.update(1.6,True)
        self.assertEqual(len(c.taps),1)
        c.update(3.6,True)
        self.assertEqual(c.state,'ARMED')
        self.assertEqual(c.taps,[])
        c.update(4,False);c.update(5.1,False)
        self.assertEqual(c.state,'STANDBY')

    def test_ready_zone_and_scaling(self):
        self.assertTrue(ready_pose(S(left=(-.66,-.32),right=(.66,-.32))))
        self.assertFalse(ready_pose(S(left=None,right=(.66,-.32))))
        self.assertGreater(guide_radius(280,1280,720),guide_radius(140,1280,720))
        self.assertEqual(guide_radius(280,1280,720),2*guide_radius(140,1280,720))

    def test_mirror_projection(self):
        lm=[S(x=0.,y=0.,visibility=0.) for _ in range(33)]
        lm[11]=S(x=.4,y=.5,visibility=1.)
        lm[12]=S(x=.6,y=.5,visibility=1.)
        scale,project,signs=body_geometry(lm,1000,600)
        self.assertAlmostEqual(scale,200)
        self.assertEqual(project(0,0),(500,300))
        self.assertEqual(project(signs['right']*.5,0),(400,300))
