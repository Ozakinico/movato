import math,unittest
from dataclasses import dataclass,replace
from motion_expression import Sample,Features,ExpressionReader,IntentFollower,targets,body_sample,expression_blocked
from live_controls import Intent,Controller
from live_plan import Planner
from events import Event

class MotionExpressionTests(unittest.TestCase):
    def test_independent_features(self):
        smooth=targets(Features(.7,.5,1.2,.05,.6,.8))
        sharp=targets(Features(.7,.5,1.2,.85,.6,.8))
        self.assertEqual(smooth['energy'],sharp['energy'])
        self.assertEqual(smooth['density'],sharp['density'])
        self.assertGreater(smooth['flow'],sharp['flow'])
        self.assertGreater(sharp['tension'],smooth['tension'])
        self.assertGreater(sharp['articulation'],smooth['articulation'])
    def test_dropout_does_not_change_intent(self):
        reader=ExpressionReader();follow=IntentFollower();v=Intent(120,.8)
        for i in range(20):
            feat=reader.update(i*.04,Sample((-.8,.1),(.8,.1)))
            v=follow.update(i*.04,v,feat)
        saved=v
        self.assertIsNone(reader.update(1.,None))
        self.assertEqual(follow.update(1.,v,None),saved)
        self.assertIsNone(reader.update(1.04,Sample((-3.,.1),(3.,.1))))
    def test_explicit_stroke_excluded(self):
        r=ExpressionReader()
        for i in range(10): r.update(i*.04,Sample((-.8,.1),(.8,.1)))
        self.assertIsNone(r.update(.4,Sample((-.8,2.),(.8,2.)),excluded=True))
        self.assertIsNone(r.update(.44,Sample((-.8,.1),(.8,.1))))
    def test_motion_increases_density(self):
        r=ExpressionReader()
        for i in range(50):
            x=.9+.5*math.sin(i*.12)
            a=r.update(i*.04,Sample((-x,.1),(x,.1)))
        self.assertIsNotNone(a)
        self.assertGreater(a.activity,0.1)
    def test_tempo_control_preserves_new_axes(self):
        c=Controller(100,tempo_dynamic=True);c.arm(0);c.cue(.1,'left');c.tick(.1)
        c.intent=replace(c.intent,density=.8,flow=.2)
        c.set_mode('conduct')
        for t in (.5,1.,1.5,2.): c.hit(t,'right')
        self.assertGreater(c.intent.bpm,100)
        self.assertEqual((c.intent.density,c.intent.flow),(.8,.2))
    def test_stale_expression_discards_model(self):
        p=Planner();p.begin(10)
        v=Intent(120)
        req=p.request(v)
        p.complete(req,[Event(0,.1,60,0)])
        out=p.take(10,replace(v,density=.99),lambda *_:[Event(0,.1,62,0)])
        self.assertEqual(out.source,'fallback')
    def test_body_translation_and_scale_invariant(self):
        @dataclass
        class Point:
            x:float
            y:float
            visibility:float=1.
        def pose(scale,dx,dy):
            lm=[Point(0,0) for _ in range(33)]
            for i,x,y in ((11,.3,.3),(12,.5,.3),(15,.2,.5),(16,.6,.5)):
                lm[i]=Point(x*scale+dx,y*scale+dy)
            return lm
        a=body_sample(pose(1,0,0),1.5,{})
        b=body_sample(pose(.8,.1,.1),1.5,{})
        for x,y in zip((*a.left,*a.right),(*b.left,*b.right)):
            self.assertAlmostEqual(x,y)

    def test_direct_hold_does_not_block_normal_conducting(self):
        self.assertFalse(expression_blocked(1.,-1.))
        self.assertTrue(expression_blocked(1.,1.1))
        self.assertFalse(expression_blocked(1.2,1.1))
        self.assertTrue(expression_blocked(1.2,1.1,('prepare',)))
    def test_regular_motion_remains_usable(self):
        r=ExpressionReader(); follower=IntentFollower(); v=Intent()
        for i in range(100):
            t=i*.03
            y=.6*math.sin(t*math.pi*4)
            features=r.update(t,Sample((-.9,.1),(.9,y)))
            v=follower.update(t,v,features)
        self.assertIsNotNone(features)
        self.assertNotEqual(v.articulation,.5)

    def test_independent_arm_survives_other_arm_dropout(self):
        from motion_expression import IndependentExpressionReader,ExpressiveIntentFollower
        r=IndependentExpressionReader();follow=ExpressiveIntentFollower();v=Intent()
        for i in range(20):
            now=i*.04
            f=r.update(now,Sample((-.8,.1+.2*math.sin(i*.2)),(.8,.1) if i%2==0 else None))
            v=follow.update(now,v,f)
        self.assertIsNotNone(f)
        self.assertIsNone(f.spread)
        self.assertNotEqual(v.energy,.45)
        self.assertIsNone(r.update(.80,None))
        self.assertIsNotNone(r.update(.84,Sample((-.8,.2),None)))
        saved=v
        self.assertEqual(follow.update(.88,v,None),saved)
        self.assertIsNone(r.update(1.2,Sample((-.8,.2),None)))

    def test_relaxed_expression_does_not_change_strict_gesture_threshold(self):
        from types import SimpleNamespace
        lm=[SimpleNamespace(x=0.,y=0.,visibility=0.) for _ in range(33)]
        for i,x,y,v in ((11,.3,.3,.8),(12,.5,.3,.8),(15,.2,.5,.55)):
            lm[i]=SimpleNamespace(x=x,y=y,visibility=v)
        self.assertIsNone(body_sample(lm,1.5,{},allow_partial=True))
        f=body_sample(lm,1.5,{},allow_partial=True,shoulder_visibility=.6,wrist_visibility=.5)
        self.assertIsNotNone(f.left);self.assertIsNone(f.right)
