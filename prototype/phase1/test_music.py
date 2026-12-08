import unittest
from music import Engine, Expression, Note


class MusicTests(unittest.TestCase):
    def test_reproducible(self):
        a,b=Engine(17),Engine(17)
        self.assertEqual([a.generate() for _ in range(12)],[b.generate() for _ in range(12)])

    def test_diversity(self):
        bars=[Engine(i).generate() for i in range(20)]
        self.assertGreater(len({tuple((n.pitch,n.beat) for n in b.notes) for b in bars}),10)

    def test_bounds(self):
        for seed in range(12):
            e=Engine(seed)
            for i in range(16):
                b=e.generate(Expression(i/15,i/15,.24))
                for n in b.notes:
                    self.assertGreaterEqual(n.beat+n.offset,0)
                    self.assertLessEqual(n.beat+n.offset+n.duration,4.00001)
                    self.assertTrue(0<n.velocity<=1)
                    self.assertTrue(0<=n.pitch<=127)

    def test_direct_preserved(self):
        direct=Note("melody",61,.5,.6,.73,.07,"direct")
        b=Engine().generate(Expression(.9,.9,.24),[direct])
        self.assertEqual([n for n in b.notes if n.role=="melody"],[direct])

    def test_no_generated_drums(self):
        d=Note("kick",36,.37,.1,.8,0,"direct")
        b=Engine().generate(locked=[d])
        self.assertEqual([n for n in b.notes if n.role=="kick"],[d])
        self.assertFalse(any(n.role=="snare" for n in b.notes))

    def test_expression_density(self):
        def density(energy):
            e=Engine(51)
            return sum(len(b.notes) for b in [e.generate(Expression(energy,.5)) for _ in range(48)])
        self.assertGreater(density(.95),density(.05))

    def test_register(self):
        def pitches(register):
            e=Engine(41)
            return [n.pitch for _ in range(32) for n in e.generate(Expression(.5,register)).notes if n.role=="melody"]
        a,b=pitches(0),pitches(1)
        self.assertGreater(sum(b)/len(b),sum(a)/len(a)+3)

    def test_swing(self):
        e=Engine(4)
        notes=[n for _ in range(12) for n in e.generate(Expression(.8,.5,.2)).notes]
        self.assertTrue(any(n.offset==.2 for n in notes))
        self.assertTrue(all(n.offset==0 or n.beat%1==.5 for n in notes))

    def test_state(self):
        e=Engine(3)
        e.generate()
        self.assertTrue(e.motif)
        self.assertTrue(e.previous_voicing)
        self.assertEqual(e.generate().index,1)

    def test_invalid_lock(self):
        with self.assertRaises(ValueError):
            Engine().generate(locked=[Note("melody",60,3.9,1,.5)])


if __name__=="__main__":
    unittest.main()
