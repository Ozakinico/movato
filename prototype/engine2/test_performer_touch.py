import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from types import SimpleNamespace

from performer_touch import Touch,TouchEngine,from_motion
from live_audio import Scheduler
from live_controls import Intent
from live_plan import Planner
from live_music import register_voicing
from live_budget import LiveBudget
from events import Event
from recording import Recorder
from test_live import FakeSynth

class Synth(FakeSynth):
    def cc(self,*args):self.calls.append(('cc',*args))

class PerformerTests(unittest.TestCase):
    def test_motion_targets_have_directional_contrast(self):
        low=from_motion(Intent(),SimpleNamespace(speed=.2,spread=.15,height=.2,sharpness=.05))
        high=from_motion(Intent(),SimpleNamespace(speed=2.,spread=.8,height=.8,sharpness=.5))
        self.assertGreater(high.energy-low.energy,.5)
        self.assertGreater(high.articulation-low.articulation,.5)
        self.assertIsNone(from_motion(Intent(),None))

    def test_touch_contrast_and_stale_tracking(self):
        e=TouchEngine((40,42,48))
        e.update(0.,Touch(.15,.2,.2,.05))
        e.step(.10,.2)
        quiet,length=e.attack(40,80,.5,.10)
        self.assertAlmostEqual(length,.5)
        e.update(.20,Touch(.9,.8,.8,.95))
        e.stroke(.20,.9)
        e.step(.25,.2)
        loud,short=e.attack(40,80,.5,.25)
        self.assertGreater(loud,quiet+20)
        self.assertLess(short,.3)
        self.assertEqual(e.attack(40,80,.5,1.),(80,.5))
        self.assertEqual(e.attack(128,80,.5,.25),(80,.5))
        self.assertEqual(e.diagnostics()['adapted_attacks'],2)
        self.assertEqual(e.diagnostics()['shortened_attacks'],1)
        self.assertEqual(e.diagnostics()['stroke_count'],1)

    def test_dispatch_uses_latest_control_and_preserves_user_and_drums(self):
        r=Recorder();s=Scheduler(1000,[40,42,48,73],r,touch_programs=(40,42,48));f=Synth()
        s.note(1.4,.5,65,40,80)
        s.note(1.4,.5,60,73,77,user=True)
        s.note(1.4,.12,36,128,91)
        s.performer_control(1.,Touch(.1,.2,.2,.1))
        s.block(1.,200,f,lambda *_:None)
        s.performer_control(1.2,Touch(.9,.8,.8,.95),.8)
        s.block(1.2,200,f,lambda *_:None)
        s.block(1.4,100,f,lambda *_:None)
        s.block(1.5,500,f,lambda *_:None)
        r.drain()
        self.assertEqual(len(r.notes),3)
        n=next(n for n in r.notes if n.program==40)
        self.assertGreater(n.velocity,80)
        self.assertLess(n.duration,.3)
        self.assertAlmostEqual(n.start,0.)
        direct=next(n for n in r.notes if n.program==73)
        self.assertEqual(direct.velocity,77)
        self.assertTrue(direct.locked)
        self.assertAlmostEqual(direct.duration,.5)
        drum=next(n for n in r.notes if n.program==128)
        self.assertEqual(drum.velocity,91)
        self.assertAlmostEqual(drum.duration,.12)
        self.assertEqual(s.late,0)
        self.assertFalse(any(x[0]=='cc' and x[1] in (s.channels[73],9) for x in f.calls))
        self.assertEqual(s.touch.diagnostics()['adapted_attacks'],1)
        with TemporaryDirectory() as tmp:
            import mido
            p=Path(tmp)/'touch'
            self.assertEqual(r.save(p),3)
            payload=json.loads(p.with_suffix('.json').read_text())
            self.assertTrue(payload['dispatch_cc11'])
            midi=mido.MidiFile(str(p.with_suffix('.mid')))
            self.assertTrue(any(m.type=='control_change' and m.control==11 for m in midi))

    def test_reset_clears_pending_stroke_and_notes(self):
        s=Scheduler(1000,[40],touch_programs=(40,));f=Synth()
        s.performer_control(0.,Touch(.9,.5,.5,.9),1.)
        s.note(1.,.3,60,40,80)
        s.reset()
        s.block(0.,200,f,lambda *_:None)
        s.block(1.,500,f,lambda *_:None)
        self.assertFalse(any(x[0]=='on' for x in f.calls))
        self.assertEqual(s.touch.diagnostics()['stroke_count'],0)

    def test_embodied_planner_preserves_valid_phrase_not_stale_target(self):
        p=Planner(1,continuous_intent=True,performer_touch=True)
        p.begin(10.)
        req=p.request(Intent(energy=.2,articulation=.1),forecast=True)
        p.complete(req,[Event(0,.5,67,40,80)])
        self.assertIsNone(p.rejection_reason(req,Intent(energy=.85,articulation=.9)))
        self.assertEqual(p.rejection_reason(req,Intent(density=1.)), 'intent_density')
        p.boundary+=1.
        self.assertEqual(p.rejection_reason(req,Intent()),'target_shift')

    def test_register_preserves_contour_and_locked_notes(self):
        notes=(Event(0,.3,60,40,80),Event(.4,.4,64,40,82),Event(0,1.,40,42,75))
        high,shift=register_voicing(notes,(40,42,48),Intent(register=.95))
        self.assertEqual(shift,12)
        self.assertEqual([n.pitch for n in high],[72,76,40])
        self.assertEqual(high[1].pitch-high[0].pitch,4)
        self.assertEqual(register_voicing(notes,(40,42,48),Intent(register=.95),theme=notes[:1]),(notes,0))
        locked=(replace(notes[0],locked=True),*notes[1:])
        self.assertEqual(register_voicing(locked,(40,42,48),Intent(register=.95)),(locked,0))

    def test_shorter_reserve_still_accounts_for_measured_tail(self):
        b=LiveBudget()
        for _ in range(3):b.observe_inference(.20,2.22,True)
        lead=b.request_lead(2.22,.30,floor=.25,warmup=3,min_seconds=.55)
        self.assertGreaterEqual(lead,.30+.55+.12)
        self.assertLess(lead,1.1)
        b.observe_inference(1.8,2.22,True)
        self.assertGreater(b.request_lead(2.22,.30,floor=.25,warmup=3,min_seconds=.55),2.22)
        b.observe_inference(.1,2.22,False)
        self.assertIsNone(b.request_lead(2.22,.30,floor=.25,warmup=3,min_seconds=.55))

    def test_one_bar_forecast_retains_adjacent_committed_context(self):
        from live_plan import Phrase
        p=Planner(1,performer_touch=True)
        v=Intent(bpm=120)
        p.begin(14.)
        p.history=(Event(.2,.4,60,40,80),)
        p.history_origin=10.;p.history_seconds=2.
        p.current=Phrase('model',12.,2.,v,(Event(.3,.4,64,40,80),))
        req=p.request(v,forecast=True,now=13.)
        self.assertEqual(req.history_seconds,4.)
        self.assertEqual([n.pitch for n in req.history],[60,64])
        self.assertAlmostEqual(req.history[1].start,2.3)

    def test_motif_fitting_preserves_whole_contour(self):
        from live_music import fit_live_theme
        theme=(Event(0,.4,60,40,80),Event(.5,.4,64,40,80),Event(1.,.8,67,40,80))
        fitted=fit_live_theme(theme,2.,120)
        self.assertEqual([n.pitch for n in fitted],[60,64,67])
        self.assertLessEqual(max(n.end for n in fitted),1.3+1e-8)
        self.assertAlmostEqual(fitted[1].start/fitted[2].start,.5)
        self.assertEqual(fit_live_theme(theme,4.,120),theme)


    def test_range_calibration_maps_comfortable_movements_without_inventing_arms(self):
        from performer_calibration import PerformanceCalibration
        from motion_expression import Features
        p=PerformanceCalibration()
        p.begin(0.)
        for i in range(4):
            for j in range(20):
                t=i*2.5+.4+j*.08
                f=Features(.2 if i==0 else .6,.25+.5*j/19 if i==2 else .5,
                           .2 if i==0 else .3+1.4*j/19,.1,.5,None)
                self.assertIsNone(p.update(t,f,True))
        result=p.update(10.,None,False)
        self.assertEqual(result.axes,('spread','height','speed'))
        self.assertFalse(p.active)
        low=result.apply(Features(.2,.25,.2,.1,.5,None))
        high=result.apply(Features(.6,.75,1.7,.1,.5,None))
        self.assertLess(low.spread,.1)
        self.assertGreater(high.spread,.9)
        self.assertLess(low.height,.1)
        self.assertGreater(high.height,.9)
        self.assertGreater(high.speed,2.)
        self.assertIsNone(result.apply(replace(high,spread=None)).spread)
        self.assertIsNone(result.apply(None))

    def test_calibration_rejects_missing_or_flat_observations(self):
        from performer_calibration import PerformanceCalibration
        from motion_expression import Features
        p=PerformanceCalibration()
        p.begin(0.)
        for i in range(4):
            for j in range(20):
                p.update(i*2.5+.4+j*.08,Features(.3,.5,.2,.1,.5,None),i!=1)
        self.assertEqual(p.update(10.,None,False).axes,())
        p.begin(20.)
        for i in range(4):
            for j in range(20):
                p.update(20.+i*2.5+.4+j*.08,Features(.3,.5,.2,.1,.5,None),True)
        self.assertEqual(p.update(30.,None,False).axes,())
        p.begin(40.)
        self.assertEqual(p.prompt(42.6,True)[0],'2/4')
        p.cancel()
        self.assertIsNone(p.prompt(43.,True))


    def test_dispatch_feedback_tracks_notes_not_reverb_or_direct_notes(self):
        s=Scheduler(1000,[40,42,73],touch_programs=(40,42));f=Synth()
        s.performer_control(1.,Touch(.8,.5,.5,.1),.6)
        s.note(1.,.2,60,40,80)
        s.note(1.,.5,64,73,80,user=True)
        s.block(1.,100,f,lambda *_:None)
        active,cc,accent=s.touch_feedback
        self.assertEqual(active,1)
        self.assertEqual(cc,s.touch.cc[40])
        self.assertGreater(accent,0.)
        s.block(1.1,200,f,lambda *_:None)
        self.assertEqual(s.touch_feedback[0],0)

    def test_product_launcher_free_and_guided_are_separate(self):
        from perform import build_command
        p=Path('/tmp/take')
        free=build_command(soundfont=Path('/tmp/sf.sf2'),base=p)
        self.assertIn('--manual-transport',free)
        self.assertIn('--protect-output',free)
        self.assertNotIn('--record',free)
        self.assertNotIn('--guided-trial',free)
        guided=build_command(soundfont=Path('/tmp/sf.sf2'),base=p,guided=True,seed=1042)
        self.assertIn('--record',guided)
        self.assertIn('--guided-trial',guided)
        self.assertEqual(guided[guided.index('--trial-windows')+1],'48')
        self.assertEqual(guided[guided.index('--seed')+1],'1042')
        self.assertEqual(guided[guided.index('--log')+1],'/tmp/take-perf.json')


    def test_metronome_toggles_without_polluting_midi_or_synthesis(self):
        r=Recorder();s=Scheduler(1000,[40],r);f=Synth()
        s.beat(1.025,True)
        s.beat(1.125,False)
        s.beat(1.225,False)
        s.metronome(True)
        s.block(1.,100,f,lambda *_:None)
        self.assertEqual(s.click_offsets,[(25,True)])
        s.metronome(False)
        s.block(1.1,100,f,lambda *_:None)
        self.assertEqual(s.click_offsets,[])
        s.metronome(True)
        s.block(1.2,100,f,lambda *_:None)
        self.assertEqual(s.click_offsets,[(25,False)])
        r.drain()
        self.assertEqual(r.notes,[])
        self.assertEqual(s.late,0)
        s.beat(1.325)
        s.reset()
        s.block(1.3,100,f,lambda *_:None)
        self.assertEqual(s.click_offsets,[])

    def test_click_mixer_carries_tail_and_silences_when_disabled(self):
        import numpy as np
        from live_audio import ClickMixer
        mixer=ClickMixer(48000)
        out=np.zeros((1024,2),dtype=np.float32)
        mixer.mix(out,[(1000,True)],True)
        self.assertFalse(out[:1000].any())
        self.assertTrue(out[1000:].any())
        self.assertIsNotNone(mixer.tail)
        out[:]=0
        mixer.mix(out,[],True)
        self.assertTrue(out.any())
        out[:]=0
        mixer.mix(out,[],False)
        self.assertFalse(out.any())
        self.assertIsNone(mixer.tail)

    def test_launcher_metronome_and_wrist_only_flags(self):
        from perform import build_command
        command=build_command(soundfont=Path('/tmp/sf.sf2'),base=Path('/tmp/take'),metronome=True,no_hands=True)
        self.assertIn('--metronome',command)
        self.assertIn('--no-hands',command)
