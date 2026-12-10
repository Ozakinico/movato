import unittest,time
from dataclasses import replace
from live_plan import Planner,Phrase
from live_controls import Intent
from events import Event
from live_neural import generate_live,bridge

class Fake:
    def __init__(self,stop='horizon'):self.stop=stop;self.calls=[]
    def generate(self,seconds,seed,**kw):
        self.calls.append(kw);self.last_stats=dict(stop=self.stop,seconds=.05,covered_seconds=seconds if self.stop=='horizon' else .1)
        return (Event(0,.5,64,40),Event(.5,.5,48,42))
class LiveNeuralTests(unittest.TestCase):
    def test_strict_forecast_and_reset(self):
        p=Planner(2);v=Intent(120);p.begin(10)
        p.take(9.95,v,lambda *_:(Event(0,1,60,40),Event(2,.5,64,40),Event(1,.1,36,128)))
        req=p.request(v,forecast=True,now=10)
        self.assertEqual(req.target,14)
        self.assertEqual(req.history_seconds,4)
        self.assertTrue(any(n.start==2 for n in req.history))
        self.assertFalse(any(n.program==128 for n in req.history))
        self.assertEqual(p.history,()) # forecast is not committed memory
        p.take(13.95,v,lambda *_:())
        self.assertFalse(p.complete(req,(Event(0,.5,60,40),)))
    def test_worker_only_accepts_complete_before_deadline(self):
        p=Planner(2);p.begin(10);r=p.request(Intent(),forecast=True)
        m=Fake()
        notes,stats=generate_live(m,r,42,(40,42,48),time.monotonic()+10)
        self.assertEqual(len(notes),2);self.assertEqual(m.calls[0]['programs'],(40,42,48))
        self.assertTrue(stats['deadline_met'])
        for stop in ('deadline','event_budget','cancelled'):
            self.assertFalse(generate_live(Fake(stop),r,42,(40,42,48),time.monotonic()+10)[0])
        self.assertFalse(generate_live(Fake(),r,42,(40,42,48),time.monotonic()-1)[0])
        self.assertFalse(generate_live(Fake(),r,42,(40,42,48),time.monotonic()+10,lambda:True)[0])
    def test_bridge_never_replays_direct_or_drums(self):
        p=Phrase('model',10,4,Intent(120),(Event(0,1,64,40),Event(1,.2,67,40,locked=True),Event(0,.1,36,128)))
        notes=bridge(p,Intent(60),2,(40,42,48))
        self.assertEqual(notes,(Event(0,2,64,40),))
    def test_target_shift_rejects_accepted_ready(self):
        p=Planner(2);v=Intent(120);p.begin(10)
        r=p.request(v,forecast=True);self.assertTrue(p.complete(r,(Event(0,.5,64,40),)))
        p.boundary=10.5
        result=p.take(10.45,v,lambda *_:())
        self.assertEqual(result.source,'fallback')

    def test_benchmark_counts_only_sustained_windows(self):
        from benchmark_live_neural import benchmark
        r=benchmark(Fake(),windows=3)
        self.assertEqual(r['ai_windows'],3)
        self.assertEqual(r['bridge_windows'],0)
        self.assertEqual(len(r['rows']),3)

    def test_history_ablation_and_note_diagnostics(self):
        from benchmark_live_neural import benchmark,note_metrics
        metrics=note_metrics((Event(0,.02,60,40),Event(0,.5,64,42)),2.)
        self.assertEqual(metrics['notes_per_second'],1.)
        self.assertEqual(metrics['short_notes_under_50ms'],1)
        self.assertEqual(metrics['max_simultaneous_onsets'],2)
        for mode in ('rolling','frozen','empty'):
            m=Fake()
            r=benchmark(m,windows=3,history_mode=mode)
            self.assertEqual(r['history_mode'],mode)
            self.assertEqual(r['ai_windows'],3)
            self.assertEqual(r['rows'][0]['generated']['notes'],2)
            if mode=='empty':
                self.assertTrue(all(x['history']['notes']==0 for x in r['rows']))
            if mode=='frozen':
                self.assertTrue(all(x['history']==r['rows'][0]['history'] for x in r['rows']))

    def test_sketch_keeps_endpoints_outer_voices_and_user_input(self):
        from live_context import sketch
        dense=tuple(Event(i*.02,.04,60+i%4,48) for i in range(100))
        extra=(Event(.03,.5,40,42),Event(1.9,.2,81,40),Event(1.2,.1,36,128,locked=True))
        original=dense+extra
        s=sketch(original,2.5,120,(40,42,48),.5)
        self.assertTrue(set(extra).issubset(s))
        self.assertTrue(set(s).issubset(original))
        self.assertTrue(len(s)<len(original))
        self.assertEqual(s,sketch(original,2.5,120,(40,42,48),.5))

    def test_role_balance_softly_counteracts_dominance(self):
        from live_context import role_targets,balance_bias
        targets=role_targets((40,42,48,73,60))
        self.assertAlmostEqual(sum(targets.values()),1.)
        self.assertTrue(all(abs(v)<1e-9 for v in balance_bias({},targets,2.).values()))
        bias=balance_bias({48:100},targets,2.)
        self.assertLess(bias[48],0)
        self.assertGreater(bias[40],0)
        self.assertTrue(all(-4<=v<=4 for v in bias.values()))

    def test_experimental_worker_and_benchmark(self):
        from benchmark_live_neural import benchmark
        m=Fake()
        r=benchmark(m,windows=3,context_mode='sketch',balance=2.,include_notes=True)
        self.assertEqual(r['ai_windows'],3)
        self.assertEqual(r['context_mode'],'sketch')
        self.assertEqual(r['rows'][0]['conditioning']['notes'],2)
        self.assertEqual(len(r['rows'][0]['notes']),2)
        self.assertEqual(m.calls[-1]['role_balance'],2.)
        self.assertAlmostEqual(sum(m.calls[-1]['role_targets'].values()),1.)

    def test_adaptive_live_options_propagate(self):
        from benchmark_live_neural import benchmark
        m=Fake()
        r=benchmark(m,windows=3,context_mode='sketch',balance=2.,role_mix=.4,phrase_shape=2.)
        self.assertEqual(r['ai_windows'],3)
        self.assertEqual(r['role_mix'],.4)
        self.assertEqual(r['phrase_shape'],2.)
        self.assertEqual(m.calls[-1]['role_mix'],.4)
        self.assertEqual(m.calls[-1]['phrase_shape'],2.)

    def test_continuous_profile_crossing_preserves_small_not_large_changes(self):
        for enabled in (False,True):
            p=Planner(2,continuous_intent=enabled)
            v=Intent(108,energy=.31);p.begin(10.)
            req=p.request(v,forecast=True)
            self.assertTrue(p.complete(req,(Event(0,.5,64,40),)))
            phrase=p.take(9.9,replace(v,energy=.33),lambda *_:(),lookahead=.11)
            self.assertEqual(phrase.source,'model' if enabled else 'fallback')
            self.assertEqual(p.last_take_reason,'model' if enabled else 'profile')
        p=Planner(2,continuous_intent=True);v=Intent(108,energy=.31);p.begin(10.)
        req=p.request(v,forecast=True);p.complete(req,(Event(0,.5,64,40),))
        phrase=p.take(9.9,replace(v,energy=.70),lambda *_:(),lookahead=.11)
        self.assertEqual(phrase.source,'fallback')
        self.assertEqual(p.last_take_reason,'profile')

    def test_live_preset_applies_defaults_only_when_explicit(self):
        import argparse
        from live_preset import parse_live_args
        def parser():
            p=argparse.ArgumentParser()
            p.add_argument('--preset',choices=('adaptive-shape-m2',))
            p.add_argument('--device',default='cpu')
            p.add_argument('--bpm',type=int,default=108)
            p.add_argument('--drums',default='auto')
            return p
        a=parse_live_args(parser(),[])
        self.assertEqual(a.device,'cpu')
        b=parse_live_args(parser(),['--preset','adaptive-shape-m2','--bpm','144','--drums','manual'])
        self.assertEqual((b.device,b.precision,b.mlx_cache,b.context_mode,b.role_balance,b.phrase_shape),
                         ('mlx','float16','block','sketch',2.,2.))
        self.assertEqual((b.bpm,b.drums),(144,'manual'))
        self.assertTrue(b.neural_live)
        self.assertFalse(b.speculative_duration)

    def test_thematic_controls_preserve_motif_without_false_ai_success(self):
        p=Planner(2);p.begin(10)
        req=replace(p.request(Intent(),forecast=True),theme=(Event(0,.5,64,40),),harmony=((0,4,7),))
        model=Fake()
        notes,stats=generate_live(model,req,42,(40,42,48),time.monotonic()+10)
        self.assertEqual(stats['theme_conditioned_notes'],1)
        self.assertEqual(stats['new_generated_notes'],1)
        self.assertEqual(len(notes),2)
        self.assertFalse(any(n.locked for n in notes))
        self.assertTrue(model.calls[0]['locked'][0].locked)
        self.assertEqual(model.calls[0]['harmony_programs'],(42,48))
        class Empty(Fake):
            def generate(self,*args,**kwargs):
                super().generate(*args,**kwargs)
                return ()
        notes,stats=generate_live(Empty(),req,42,(40,42,48),time.monotonic()+10)
        self.assertEqual(notes,())
        self.assertEqual(stats['new_generated_notes'],0)
