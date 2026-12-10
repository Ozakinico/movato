import unittest,tempfile
from pathlib import Path
from dataclasses import replace
import numpy as np,mido
from events import Event
from score_core import Meter,PPQ,sounding
from tonal_score import Key
from expectant_score import MusicalIntent
from neural_score import to_score,clean_raw,generate_music
from score_mix import plan_mix,balance_stems
from score_export import write_score_midi
from audition_neural import make_comparison

class Fake:
    def __init__(self):self.calls=[]
    def generate(self,seconds,seed,**kw):
        self.calls.append(kw)
        out=[]
        beat=60/kw['bpm']
        for i in range(int(seconds/beat)):
            for j,p in enumerate(kw['programs'][:3]):
                out.append(Event(i*beat,.75*beat,67+j*3,p))
        return out

class NeuralScoreTests(unittest.TestCase):
    def test_polyphony_and_pitch_preservation(self):
        ns=(Event(0,.5,64,40),Event(0,.5,67,40),Event(.5,1.,69,40),Event(0,1.,48,42))
        score,r=to_score(ns,2,120,Meter(),Key(),(40,42,48))
        self.assertEqual(r['score_notes'],4);self.assertEqual(r['pitch_changes'],0)
        self.assertEqual(sorted(n.pitch for v in score.voices for n,_,_ in sounding(v)),[48,64,67,69])
        self.assertEqual(len(score.voices),3)
    def test_offgrid_locked_rejected(self):
        with self.assertRaises(ValueError):to_score((Event(.04,.5,60,40,locked=True),),2,120,Meter(),Key(),(40,42,48))
    def test_exact_locked_anchor(self):
        ns=(Event(0,1.,64,40,locked=True),Event(0,.5,48,42))
        score,r=to_score(ns,2,120,Meter(),Key(),(40,42,48))
        n,end,_=next(sounding(score.voices[0]))
        self.assertTrue(n.locked);self.assertEqual(end,2*PPQ)
    def test_clean_overlap(self):
        ns=(Event(0,1,60,40),Event(.5,1,60,40))
        clean,r=clean_raw(ns,2,(40,42,48))
        self.assertEqual(clean[0].end,.5);self.assertEqual(r['trimmed'],1)
    def test_actual_multi_program_requests_and_context(self):
        model=Fake();p=MusicalIntent()
        raw,trace=generate_music(model,8,120,Meter(),Key(),(40,42,48),(p,)*8,42)
        self.assertEqual(len(trace),2)
        self.assertEqual(model.calls[0]['programs'],(40,42,48))
        self.assertTrue(model.calls[-1]['history'])
        self.assertTrue(raw)
    def test_conditioned_comparison(self):
        model=Fake()
        raw,score,base,r=make_comparison(model,4,108,42,Meter(),Key(),MusicalIntent(),'chamber','steady',conditioned=True,candidates=1)
        self.assertTrue(model.calls[0]['locked'])
        self.assertNotIn(40,model.calls[0]['programs'])
        self.assertTrue(any(n.locked for n in raw))
        self.assertEqual(len([v for v in base.voices if v.name.startswith('lead')]),1)
        self.assertEqual(r['adaptation']['pitch_changes'],0)
    def test_midi_channel_mix(self):
        score,_=to_score((Event(0,1,64,40),Event(0,1,48,42)),2,120,Meter(),Key(),(40,42,48))
        mix=plan_mix(score)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.mid';write_score_midi(p,score,mix=mix)
            for tr in mido.MidiFile(p).tracks[1:]:
                self.assertEqual({m.control for m in tr if m.type=='control_change'},{7,10,91})
        self.assertNotEqual(*[c.volume for c in mix.values()])
    def test_measured_balance_no_clipping_and_silence(self):
        x=np.ones((4410,2))*.3;y=x*.8;z=np.zeros_like(x)
        out,r=balance_stems({'lead':x,'inner':y,'silent':z},{'lead':'lead','inner':'inner','silent':'color'})
        self.assertLess(r['stem_gain']['inner'],1)
        self.assertEqual(r['stem_gain']['silent'],1)
        self.assertLessEqual(np.max(np.abs(out)),.89+1e-9)

    def test_learned_durations_and_role_expression(self):
        from score_export import save_score
        from midi_io import read_midi
        ns=(Event(0,1.,64,40,locked=True),Event(0,.5,48,42))
        score,_=to_score(ns,2,120,Meter(),Key(),(40,42,48))
        mix=plan_mix(score,(.2,.9))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'test.mid'
            write_score_midi(path,score,mix=mix,expressive=False)
            result=read_midi(path)
            self.assertEqual(next(n.duration for n in result if n.program==40),1.)
            tracks=mido.MidiFile(path).tracks[1:]
            values=[[n.value for n in tr if n.type=='control_change' and n.control==11] for tr in tracks]
            self.assertNotEqual(values[0],values[1])
    def test_conditioned_windows_keep_all_anchors(self):
        from audition_neural import source_anchors
        from tonal_score import compose_score
        from metrical_rhythm import RhythmIntent
        score,_=compose_score(8,108,42,Meter(),RhythmIntent())
        anchors=source_anchors(score,40);p=MusicalIntent()
        raw,trace=generate_music(Fake(),8,108,Meter(),Key(),(40,42,48),(p,)*8,42,anchors=anchors,candidates=1,block_bars=2)
        got=[n for n in raw if n.locked]
        self.assertEqual(len(got),len(anchors))
        for a,b in zip(anchors,got):
            self.assertEqual(a.pitch,b.pitch);self.assertAlmostEqual(a.start,b.start);self.assertAlmostEqual(a.duration,b.duration)

    def test_learned_lead_first_uses_actual_model_twice(self):
        model=Fake()
        raw,score,base,r=make_comparison(model,4,108,42,Meter(),Key(),MusicalIntent(),'chamber','steady',lead_first=True,candidates=1)
        self.assertEqual(model.calls[0]['programs'],(40,))
        self.assertEqual(model.calls[0]['profile'],'lead')
        self.assertNotIn(40,model.calls[1]['programs'])
        self.assertTrue(model.calls[1]['locked'])
        self.assertTrue(r['lead_generation'])
        self.assertTrue(all(n.pitch==67 for n in raw if n.locked))
    def test_instrument_priors_are_soft(self):
        from neural_score import role_priors
        p=role_priors((40,42,48,73,60))
        self.assertLess(p[42][1],p[40][1])
        self.assertGreater(p[42][2],p[60][2])

    def test_polyphonic_lanes_share_instrument_fader(self):
        from score_mix import instrument_groups
        ns=(Event(0,1,64,40),Event(0,1,67,40),Event(0,1,48,42))
        s,_=to_score(ns,2,120,Meter(),Key(),(40,42,48))
        m=plan_mix(s)
        groups=instrument_groups(s,m)
        self.assertEqual(len(groups),2)
        lead=groups[(40,'lead')]
        self.assertEqual(m[lead[0].name],m[lead[1].name])
    def test_generated_phrasing_keeps_timing_and_locks(self):
        from neural_performance import shape_neural
        ns=(Event(0,.5,64,40,locked=True),Event(.5,.5,67,40),Event(1,1,48,42))
        s,_=to_score(ns,2,120,Meter(),Key(),(40,42,48))
        b=shape_neural(s,(.2,.9))
        for a,v in zip(s.voices,b.voices):
            for x,y in zip(a.symbols,v.symbols):
                self.assertEqual(replace(y,velocity=x.velocity),x)
                if x.locked:self.assertEqual(x,y)

    def test_reopen_and_remix_keeps_entire_score(self):
        from score_export import save_score
        from remix_neural import reopen,edit_mix
        ns=(Event(0,1,64,40),Event(0,1,67,40),Event(0,1,48,42))
        s,_=to_score(ns,2,120,Meter(),Key(),(40,42,48))
        mix=plan_mix(s,(.2,.9))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source'
            save_score(p,s,mix=mix,expressive=False)
            restored,old,g,data=reopen(p.with_suffix('.json'))
            self.assertEqual(restored,s);self.assertEqual(old,mix)
            self.assertFalse(data['expressive_gate'])
            edited=edit_mix(s,old,volume=((40,85),),pan=((40,40),))
            self.assertTrue(all(edited[v.name].volume==85 and edited[v.name].pan==40 for v in s.voices if v.program==40))
            self.assertTrue(all(edited[v.name]==old[v.name] for v in s.voices if v.program==42))
            with self.assertRaises(ValueError):edit_mix(s,old,volume=((73,100),))
