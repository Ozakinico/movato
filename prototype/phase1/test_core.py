import unittest
from core import Session, Strike


class SessionTests(unittest.TestCase):
    def armed(self):
        s = Session()
        s.pose(0, True)
        s.pose(.5, True)
        self.assertEqual(s.state, 'ARMED')
        return s

    def test_no_auto_start(self):
        s = Session()
        for i in range(12):
            s.pose(i, False)
            self.assertIsNone(s.hit(i))
            self.assertIsNone(s.tick(i))

    def test_count_in(self):
        s = self.armed()
        for t in (1, 1.5, 2, 2.5):
            self.assertIsNone(s.hit(t))
        self.assertAlmostEqual(s.bpm, 120)
        self.assertIsNone(s.tick(2.99))
        self.assertEqual(s.tick(3), 'start')
        self.assertIsNone(s.tick(3.1))
        self.assertEqual(s.hit(3.2), 'drum')

    def test_irregular(self):
        s = self.armed()
        for t in (1, 1.4, 2.2, 2.6):
            s.hit(t)
        self.assertEqual(s.state, 'COUNT_IN')
        self.assertIsNone(s.tick(3.5))

    def test_tracking_lost_cancels(self):
        s = self.armed()
        for t in (1, 1.5, 2, 2.5):
            s.hit(t)
        s.pose(2.6, False, False)
        self.assertEqual(s.state, 'STANDBY')
        self.assertIsNone(s.tick(3))

    def test_expired_arm(self):
        s = self.armed()
        s.pose(5, False)
        self.assertEqual(s.state, 'STANDBY')

    def test_expired_count(self):
        s = self.armed()
        s.hit(1)
        s.pose(2.6, False)
        self.assertEqual(s.state, 'STANDBY')

    def test_duplicate_tap(self):
        s = self.armed()
        s.hit(1)
        s.hit(1.05)
        self.assertEqual(len(s.taps), 1)

    def test_reset(self):
        s = self.armed()
        s.reset()
        self.assertIsNone(s.bpm)
        self.assertEqual(s.state, 'STANDBY')


class StrikeTests(unittest.TestCase):
    def test_downstroke(self):
        d = Strike()
        self.assertIsNone(d.update(0, 0))
        self.assertIsNone(d.update(.04, .1))
        self.assertIsNotNone(d.update(.08, .1))
        self.assertIsNone(d.update(.12, .1))

    def test_tracking_loss(self):
        d = Strike()
        d.update(0, 0)
        d.update(.04, .1)
        d.update(.05, 0, False)
        self.assertIsNone(d.update(.08, .1))

    def test_slow_movement(self):
        d = Strike()
        for i in range(8):
            self.assertIsNone(d.update(i*.04, i*.01))


if __name__ == '__main__':
    unittest.main()
