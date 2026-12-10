import unittest
from live_budget import LiveBudget
from summarize_live_perf import summarize

class LiveBudgetTests(unittest.TestCase):
    def test_margin_tracks_control_loop_jitter(self):
        b=LiveBudget()
        for i in range(120):b.observe(i*.025)
        self.assertAlmostEqual(b.lookahead(.05),.24)
        for i in range(120):b.observe(4+i*.15)
        self.assertGreater(b.lookahead(.05),.35)
        self.assertLessEqual(b.lookahead(2),.60)

    def test_no_false_pass_for_bridge_or_short_run(self):
        rows=[{'camera':0},{'composer':'neural-live'},{'phrase':'fallback'}]
        rows += [{'phrase':'model'},{'phrase':'bridge'}]
        rows += [{'neural_inference':{'rtf':.2,'deadline_met':True}}]
        rows += [{'audio_flags':0,'late_events':0,'callback_peak':.1,
                  'performance_sample':{'fps':30,'frame_p95_ms':40},'state':'PERFORMING'}]
        r=summarize(rows)
        self.assertEqual(r['ai_fraction'],.5)
        self.assertFalse(r['target_met'])
        self.assertEqual(r['startup_sources'],['fallback'])
