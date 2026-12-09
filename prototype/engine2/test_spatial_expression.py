import unittest
from dataclasses import dataclass,replace
from motion_expression import body_sample,Sample,ExpressionReader,Features,targets,IntentFollower
from live_controls import Intent
from playing import expression_values

@dataclass
class Point:
    x:float
    y:float
    z:float=0.
    visibility:float=1.

class SpatialTests(unittest.TestCase):
    def pose(self,z):
        lm=[Point(0.,0.,visibility=0.) for _ in range(33)]
        for i,x,y in ((11,.3,.3),(12,.5,.3),(13,.2,.4),(14,.6,.4),(15,.1,.5),(16,.7,.5)):
            lm[i]=Point(x,y,z if i in (15,16) else 0.)
        return lm
    def test_relative_depth_and_arm_extension(self):
        near=body_sample(self.pose(-.1),1.5,{})
        far=body_sample(self.pose(.1),1.5,{})
        self.assertGreater(near.reach,far.reach)
        self.assertGreater(near.extension,.95)
    def test_missing_depth_leaves_presence_unchanged(self):
        f=Features(.5,.5,.5,.5,.5,None)
        v=replace(Intent(),presence=.8)
        self.assertNotIn('presence',targets(f))
        self.assertEqual(IntentFollower().update(1.,v,f).presence,.8)
    def test_depth_does_not_change_tempo(self):
        f=Features(.5,.5,.5,.5,.5,None,1.,.9,.2)
        v=Intent(120)
        for i in range(10): v=IntentFollower().update(i*.1,v,f)
        self.assertEqual(v.bpm,120)
        self.assertGreater(v.presence,.5)
    def test_presence_controls_expression_not_tempo(self):
        v=Intent()
        self.assertGreater(expression_values(replace(v,presence=1))[1],expression_values(replace(v,presence=0))[1])
