import unittest
try:
    import numpy as np
except ImportError:
    np=None
from room import Room

@unittest.skipIf(np is None,"optional numpy")
class RoomTests(unittest.TestCase):
    def test_disabled_is_bit_exact(self):
        r=Room(1000,16,0)
        data=np.ones((16,2),dtype=np.float32)
        before=data.copy()
        r.process(data)
        np.testing.assert_array_equal(before,data)

    def test_tail_and_reset(self):
        r=Room(1000,16,.18)
        x=np.zeros((16,2),dtype=np.float32)
        x[0,0]=1
        r.process(x)
        tail=[]
        for i in range(10):
            x=np.zeros((16,2),dtype=np.float32)
            r.process(x)
            tail.append(np.max(np.abs(x)))
        self.assertGreater(max(tail),0)
        self.assertLess(max(tail),1)
        r.reset()
        x.fill(0)
        r.process(x)
        self.assertEqual(float(np.max(np.abs(x))),0)
