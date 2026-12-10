import unittest
import argparse
from events import Event
from live_controls import Intent
from live_music import expressive_render,unison_metrics
from live_preset import parse_live_args

class LiveMusicTests(unittest.TestCase):
    def test_revoice_preserves_count_timing_and_user_note(self):
        programs=(40,42,48,73,60)
        ns=(Event(0,.4,72,40,72),Event(0,.4,72,48,72),Event(0,.5,48,42,72),
            Event(.5,.25,74,40,72),Event(.5,.25,74,48,72),Event(.5,.25,50,42,72),
            Event(.9,.2,68,73,90,True))
        out,stats=expressive_render(ns,programs,Intent(120,.6),2.,harmony=((0,4,7),(2,5,9)))
        self.assertEqual(len(ns),len(out))
        self.assertEqual(sorted((n.start,n.duration,n.program) for n in ns),sorted((n.start,n.duration,n.program) for n in out))
        self.assertEqual([n.pitch for n in out if n.program==40],[72,74])
        self.assertIn(ns[-1],out)
        self.assertGreater(stats['revoiced'],0)
        self.assertLess(unison_metrics(out,programs)['lead_unison_fraction'],unison_metrics(ns,programs)['lead_unison_fraction'])
        self.assertGreater(len({n.velocity for n in out}),1)

    def test_preserve_internal_theme_pitch_and_intentional_climax_unison(self):
        notes=(Event(0,.4,72,40),Event(0,.4,72,48))
        out,stats=expressive_render(notes,(40,42,48),Intent(),2.,theme=(notes[1],))
        self.assertEqual(stats['revoiced'],0)
        self.assertEqual({n.pitch for n in out},{72})
        out,stats=expressive_render(notes,(40,42,48),Intent(),2.,section='climax')
        self.assertEqual(stats['revoiced'],0)

    def test_expressive_preset_is_explicit(self):
        def parser():
            p=argparse.ArgumentParser()
            p.add_argument('--preset',choices=('adaptive-shape-m2','expressive-m2'))
            p.add_argument('--block',type=int,default=256)
            return p
        self.assertEqual(parse_live_args(parser(),['--preset','adaptive-shape-m2']).block,256)
        a=parse_live_args(parser(),['--preset','expressive-m2'])
        self.assertEqual(a.block,1024)
        self.assertTrue(a.independent_expression and a.preload_sf2 and a.thematic_live)
        self.assertEqual(parse_live_args(parser(),['--preset','expressive-m2','--block','512']).block,512)
