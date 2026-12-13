import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from performer_pulse import PerformerPulse
from performer_touch import Touch
from live_audio import Scheduler
from live_music import distribute_polyphonic_role
from events import Event
from recording import Recorder
from test_performer_touch import Synth

class PerformerPulseTests(unittest.TestCase):
    def test_regular_pulse_predicts_one_beat_and_slews(self):
        p=PerformerPulse()
        for t in (0.,.5,1.,1.5):self.assertTrue(p.tap(t,108))
        self.assertAlmostEqual(p.prediction(1.51),2.)
        self.assertEqual(p.next_bpm(1.6,108),114)
        self.assertIsNone(p.prediction(2.2))
        self.assertEqual(p.next_bpm(2.2,108),108)
        p.reset()
        self.assertIsNone(p.prediction(3.))

    def test_double_missed_and_irregular_beats(self):
        p=PerformerPulse()
        for t in (0.,.5,1.,1.5):p.tap(t,120)
        self.assertFalse(p.tap(1.62,120))
        self.assertEqual(p.last,1.5)
        p.tap(2.5,120)
        self.assertIsNone(p.prediction(2.51))
        p.reset()
        for t in (0.,.4,1.05,1.45):p.tap(t,120)
        self.assertIsNone(p.prediction(1.46))

    def test_sync_only_near_future_lead_and_excludes_locked(self):
        r=Recorder();s=Scheduler(1000,[40,42],r,touch_programs=(40,42),stroke_sync=True);f=Synth()
        s.note(1.05,.3,65,40,80)
        s.note(1.05,.3,48,42,80)
        s.note(1.06,.3,70,40,80,user=True)
        # Locked note within the onset group must not be moved.
        s.performer_control(.95,Touch(),.7)
        s.block(1.,100,f,lambda *_:None)
        s.block(1.1,400,f,lambda *_:None)
        r.drain()
        self.assertEqual(len(r.notes),3)
        n={x.pitch:x for x in r.notes}
        self.assertAlmostEqual(n[65].start,0.)
        self.assertAlmostEqual(n[48].start,.05)
        self.assertAlmostEqual(n[70].start,.06)
        self.assertTrue(n[70].locked)
        self.assertEqual(s.pulse_diagnostics()['synced_attacks'],1)

    def test_sync_never_pulls_stale_or_far_attacks(self):
        s=Scheduler(1000,[40],touch_programs=(40,),stroke_sync=True);f=Synth()
        s.note(1.2,.2,60,40,80)
        s.performer_control(.70,Touch(),.9)
        s.block(1.,100,f,lambda *_:None)
        s.performer_control(1.05,Touch(),.9)
        s.block(1.1,100,f,lambda *_:None)
        self.assertEqual(s.synced_attacks,0)
        s.block(1.2,100,f,lambda *_:None)
        self.assertEqual(s.synced_attacks,0)

    def test_predicted_accent_does_not_create_notes(self):
        r=Recorder();s=Scheduler(1000,[40],r,touch_programs=(40,),stroke_sync=True);f=Synth()
        s.note(1.10,.15,65,40,80)
        s.performer_control(.99,Touch(),prediction=1.10)
        s.block(1.,200,f,lambda *_:None)
        s.block(1.2,200,f,lambda *_:None)
        r.drain()
        self.assertEqual(len(r.notes),1)
        self.assertEqual(s.predicted_attacks,1)
        self.assertEqual(s.synced_attacks,0)

    def test_role_continuity_preserves_music_and_solos(self):
        notes=tuple(Event(t,.18,p,48,72) for t in (0.,.5,1.,1.5) for p in (55,67))
        out,n=distribute_polyphonic_role(notes,(40,42,48))
        self.assertEqual(n,2)
        self.assertEqual([(x.start,x.duration,x.pitch) for x in out],[(x.start,x.duration,x.pitch) for x in notes])
        self.assertEqual({x.program for x in out},{40,48})
        mono=tuple(Event(i*.25,.18,67,48,72) for i in range(8))
        self.assertEqual(distribute_polyphonic_role(mono,(40,42,48)),(mono,0))
        self.assertEqual(distribute_polyphonic_role(notes,(40,42,48),theme=notes),(notes,0))
        locked=tuple(replace(x,locked=x.pitch==67) for x in notes)
        self.assertEqual(distribute_polyphonic_role(locked,(40,42,48)),(locked,0))

    def test_launch_modes_are_opt_in(self):
        from perform import build_command
        args=dict(soundfont=Path('/tmp/a.sf2'),base=Path('/tmp/take'))
        self.assertNotIn('--stroke-sync',build_command(**args))
        responsive=build_command(**args,responsive=True)
        self.assertIn('--stroke-sync',responsive)
        self.assertIn('--no-hands',responsive)
        self.assertIn('--role-continuity',responsive)
        self.assertEqual(responsive[responsive.index('--motion')+1],'lite')
        self.assertIn('--pulse-follow',build_command(**args,conduct=True))


    def test_control_submit_statistics_and_camera_override(self):
        from live_budget import LiveBudget
        from perform import build_command
        b=LiveBudget()
        for delay in (.01,.02,.03,.04):b.observe_control_submit(delay)
        b.observe_control_submit(-1.)
        b.observe_control_submit(float('nan'))
        self.assertEqual(b.control_telemetry(),dict(samples=4,median_ms=30.,p95_ms=40.))
        args=dict(soundfont=Path('/tmp/a.sf2'),base=Path('/tmp/take'),responsive=True)
        cmd=build_command(**args)
        self.assertEqual(cmd[cmd.index('--camera-height')+1],'480')
        cmd=build_command(**args,camera_height=720)
        self.assertEqual(cmd[cmd.index('--camera-height')+1],'720')

    def test_tempo_change_preserves_committed_bar_and_rescales_next(self):
        from live_plan import Planner
        from live_controls import Intent
        p=Planner(1,performer_touch=True)
        p.begin(10.)
        p.take(10.,Intent(bpm=108),lambda *_:())
        current=p.current
        req=p.request(Intent(bpm=108),forecast=True,now=11.)
        p.complete(req,[Event(0.,.5,67,40,80)])
        boundary=p.boundary
        next_bar=p.take(boundary-.05,Intent(bpm=114),lambda *_:())
        self.assertEqual(next_bar.source,'model')
        self.assertAlmostEqual(next_bar.origin,boundary)
        self.assertAlmostEqual(next_bar.seconds,240/114)
        self.assertAlmostEqual(next_bar.notes[0].duration,.5*108/114)
        self.assertAlmostEqual(current.seconds,240/108)


    def test_grid_mode_keeps_onset_but_preserves_predicted_accent(self):
        r=Recorder();s=Scheduler(1000,[40],r,touch_programs=(40,),stroke_sync=True,preserve_grid=True);f=Synth()
        s.note(1.05,.15,65,40,80)
        s.performer_control(.96,Touch(),.7,prediction=1.05)
        s.block(1.,100,f,lambda *_:None)
        s.block(1.1,200,f,lambda *_:None)
        r.drain()
        self.assertEqual(len(r.notes),1)
        self.assertEqual(s.synced_attacks,0)
        self.assertEqual(s.predicted_attacks,1)

    def test_preview_resolution_independent_of_capture(self):
        from perform import build_command
        args=dict(soundfont=Path('/tmp/a.sf2'),base=Path('/tmp/take'),responsive=True)
        cmd=build_command(**args,preview_width=1280,beat_grid=True)
        self.assertEqual(cmd[cmd.index('--camera-height')+1],'480')
        self.assertEqual(cmd[cmd.index('--preview-width')+1],'1280')
        self.assertIn('--no-free-generated-timing',cmd)


    def test_follow_mode_acquires_tempo_faster_and_keeps_short_lived_target(self):
        p=PerformerPulse(follow=True)
        for t in (0.,.46,.93):self.assertTrue(p.tap(t,108))
        self.assertAlmostEqual(p.target_bpm(.94),60/.465)
        self.assertEqual(p.next_bpm(.94,108),121)
        p.tap(1.59,121)  # inconsistent with preceding interval
        self.assertIsNone(p.prediction(1.60))
        self.assertAlmostEqual(p.target_bpm(1.60),60/.465)
        self.assertIsNone(p.target_bpm(2.5))
        self.assertEqual(p.next_bpm(2.5,121),121)
        p.reset()
        self.assertIsNone(p.target_bpm(3.))

    def test_follow_mode_acquires_slower_beats_and_rejects_double_or_missed_taps(self):
        p=PerformerPulse(follow=True)
        for t in (0.,.66,1.33):self.assertTrue(p.tap(t,108))
        self.assertAlmostEqual(p.target_bpm(1.34),60/.665)
        self.assertEqual(p.next_bpm(1.34,108),95)
        self.assertFalse(p.tap(1.48,95))
        p.tap(2.66,95)
        self.assertIsNone(p.target_bpm(2.67))
