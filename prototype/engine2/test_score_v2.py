import unittest,tempfile,json
from pathlib import Path
from dataclasses import replace
from score_core import *
from metrical_rhythm import RhythmIntent,legal_value
from expectant_score import MusicalIntent,compose_expectant
from tonal_score import Key
from audition_score_v2 import make_studies,model_proposals
from score_intent import recorded_trajectory
from events import Event
from score_groove import performance
from orchestration import RANGES

def melody(s):
    return sorted((n.start,n.pitch,end) for v in s.voices if v.name=='melody' or v.name.startswith('lead ') for n,end,_ in sounding(v))

class ScoreV2Tests(unittest.TestCase):
    def test_notated_weak_beat_split(self):
        self.assertEqual(split_value(PPQ,3*PPQ,Meter()),((PPQ,PPQ),(2*PPQ,2*PPQ)))
        ns=tied_note(PPQ,3*PPQ,60,Meter())
        self.assertTrue(ns[0].tie_out and ns[1].tie_in)
    def test_suite_identical_melody_and_valid_program_ranges(self):
        for meter in (Meter(3),Meter(4)):
            s=make_studies(8,108,42,meter,MusicalIntent(),Key('C'),0,'orchestral','expansive',.09,.2)
            line=melody(s['melody'][0])
            for score,report,groove in s.values():
                self.assertEqual(melody(score),line)
                for v in score.voices:
                    lo,hi=RANGES.get(v.program,(0,127))
                    self.assertTrue(all(lo<=n.pitch<=hi for n in v.symbols if n.pitch is not None))
                    events=performance(v,score,groove)
                    self.assertTrue(all(x[2]<=y[1] for x,y in zip(events,events[1:])))
    def test_trajectory_ignores_standby_and_changes_score_expression(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'record.json'
            p.write_text(json.dumps(dict(format='movato-dispatch-v1',controls=[
                dict(time=0,state='STANDBY',intent={'energy':1}),
                dict(time=2,state='PERFORMING',intent={'energy':.15,'density':.15,'flow':.85}),
                dict(time=8,state='PERFORMING',intent={'energy':.9,'density':.9,'flow':.3})])))
            base=MusicalIntent()
            intents=recorded_trajectory(p,8,base)
            self.assertLess(intents[0].energy,intents[-1].energy)
            self.assertLess(intents[0].rhythm.density,intents[-1].rhythm.density)
            s,r=compose_expectant(8,108,42,Meter(),base,bar_intents=intents)
            self.assertEqual(r['bar_intents'][0]['energy'],intents[0].energy)
            self.assertNotEqual(s,compose_expectant(8,108,42,Meter(),base)[0])
    def test_model_window_rebase(self):
        class Model:
            def __init__(self):self.calls=[]
            def generate(self,seconds,seed,**kw):
                self.calls.append((seconds,kw['history_seconds']))
                return [Event(0,.2,60,0),Event(.5,.2,62,0),Event(1,.2,64,0)]
        m=Model();key=Key();intent=MusicalIntent()
        ns=model_proposals(m,8,Meter(),43,42,key,0,(intent,)*8)
        self.assertGreater(len(m.calls),1)
        self.assertTrue(all(a+b<=30 for a,b in m.calls))
        self.assertGreater(ns[-1].start,10)
        s,r=compose_expectant(4,108,42,Meter(),intent,key,model_notes=ns)
        self.assertGreater(r['model_proposal_notes'],0)
    def test_groove_does_not_change_written_metric(self):
        s=make_studies(8,108,42,Meter(),MusicalIntent(),Key(),0,'compact','rhythmic',.12,.5)
        score=s['groove'][0]
        for v in score.voices:
            for n in v.symbols:
                if n.intent!='syncopation':self.assertTrue(legal_value(score.meter,n.start%score.meter.ticks,n.duration))
