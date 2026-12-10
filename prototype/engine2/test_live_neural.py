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
