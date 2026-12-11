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

    def test_live_gate_requires_paired_results_and_completed_camera_trial(self):
        rows=[{'event':'configuration','schema':2,'camera':0,'keyboard':False,'preset':'adaptive-shape-m2'},
              {'composer':'neural-live','epoch':2},{'phrase':'fallback'}]
        for seq in range(1,101):
            rows += [{'neural_request':{'seconds':4.},'sequence':seq,'epoch':2},
                     {'neural_inference':{'rtf':.2,'worker_seconds':.81,'deadline_met':True},'sequence':seq,'epoch':2,'accepted':True},
                     {'phrase':'model','sequence':seq,'request_epoch':2}]
        rows += [{'interaction_sample':{'tracked':True,'features':{'speed':.2},'intent':{'energy':.5}}},
                 {'audio_flags':0,'late_events':0,'callback_peak':.1,
                  'performance_sample':{'fps':30,'frame_p95_ms':40},'state':'PERFORMING'},
                 {'event':'session_end','trial_finished':True,'audio_flags':0,'late_events':0,'callback_peak':.1}]
        r=summarize(rows)
        self.assertTrue(r['target_met']);self.assertEqual(r['matched_ai_windows'],100)
        self.assertAlmostEqual(r['worker_median_rtf'],.2025)
        self.assertFalse(summarize(rows[:-1])['target_met'])
        missing=[x for x in rows if not ('neural_inference' in x and x['sequence']==50)]
        self.assertFalse(summarize(missing)['target_met'])
        missing=[x for x in rows if 'interaction_sample' not in x]
        self.assertFalse(summarize(missing)['target_met'])
        self.assertFalse(summarize(rows+[{'error':'camera_read_failed'}])['target_met'])

    def test_musical_metrics_excludes_direct_and_drums(self):
        from live_preset import musical_metrics
        from events import Event
        notes=(Event(0,.25,60,40),Event(0,.02,64,42),Event(0,.1,36,128),Event(0,.2,70,0,locked=True))
        m=musical_metrics(notes,2.)
        self.assertEqual(m['notes'],2)
        self.assertEqual(m['programs'],{'40':1,'42':1})
        self.assertEqual(m['short_note_fraction'],.5)

    def test_guided_task_progression(self):
        from live_preset import trial_task,TRIAL_TASKS
        self.assertEqual(trial_task(0,100)[0],'startup')
        self.assertEqual(trial_task(1,100),TRIAL_TASKS[0])
        self.assertEqual(trial_task(100,100),TRIAL_TASKS[-1])
        self.assertEqual([trial_task(i,8) for i in range(1,9)],list(TRIAL_TASKS))

    def test_responsive_request_lead_is_conservative_and_resets_on_failure(self):
        b=LiveBudget()
        self.assertIsNone(b.request_lead(4.,.32))
        for _ in range(7):b.observe_inference(.9,4.,True)
        self.assertIsNone(b.request_lead(4.,.32))
        b.observe_inference(1.2,4.,True)
        self.assertGreaterEqual(b.request_lead(4.,.32),.32+.65*4+.12)
        self.assertLess(b.request_lead(4.,.32),4.)
        b.observe_inference(3.7,4.,True)
        self.assertGreater(b.request_lead(4.,.32),4.)
        b.observe_inference(4.,4.,False)
        self.assertIsNone(b.request_lead(4.,.32))

    def test_recording_output_paths_cannot_overwrite_log(self):
        from recording import recording_paths,validate_output_paths
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            base=Path(tmp)/'trial'
            dispatch,midi=recording_paths(base)
            self.assertEqual(dispatch,base.with_suffix('.json'))
            self.assertEqual(midi,base.with_suffix('.mid'))
            for path in (dispatch,midi):
                with self.assertRaisesRegex(ValueError,'overlap'):
                    validate_output_paths(path,base)
            validate_output_paths(Path(tmp)/'trial-perf.json',base)
            validate_output_paths(dispatch,None)
            dispatch.write_text('keep')
            alias=Path(tmp)/'alias.json'
            alias.symlink_to(dispatch)
            with self.assertRaisesRegex(ValueError,'overlap'):
                validate_output_paths(alias,base)
            self.assertEqual(dispatch.read_text(),'keep')

    def test_dispatch_recording_is_not_a_performance_log(self):
        with self.assertRaisesRegex(ValueError,'dispatch recording'):
            summarize({'format':'movato-dispatch-v1','notes':[],'controls':[]})
        with self.assertRaisesRegex(ValueError,'JSON array'):
            summarize(['invalid'])

    def test_expressive_reserve_floor_keeps_observed_worst_case(self):
        b=LiveBudget()
        for _ in range(8):b.observe_inference(.4,4.,True)
        self.assertLess(b.request_lead(4.,.32,floor=.35),b.request_lead(4.,.32))
        self.assertGreaterEqual(b.request_lead(4.,.32,floor=.35),.32+1.4+.12)
        b.observe_inference(3.,4.,True)
        self.assertGreater(b.request_lead(4.,.32,floor=.35),4.)
        b.observe_inference(.1,4.,False)
        self.assertIsNone(b.request_lead(4.,.32,floor=.35))

    def test_callback_diagnostics_do_not_hide_overrun(self):
        from live_audio import LiveAudio,ClickMixer
        from types import SimpleNamespace
        from unittest.mock import patch
        a=LiveAudio.__new__(LiveAudio)
        a.rate=48000;a.flags=0;a.callback_load=0.;a.callback_peak=0.
        a.callback_count=0;a.callback_overruns=0;a.callback_worst=None
        a.synth=None;a.scheduler=SimpleNamespace(block=lambda *args:None,click_offsets=[],metronome_enabled=False)
        a.click_mixer=ClickMixer(a.rate)
        with patch('live_audio.time.perf_counter',side_effect=[0.,.03,.04,.041]):
            a.callback(None,1024,SimpleNamespace(outputBufferDacTime=0),False)
            a.callback(None,1024,SimpleNamespace(outputBufferDacTime=0),False)
        self.assertEqual(a.callback_diagnostics()['callback_overruns'],1)
        self.assertEqual(a.callback_diagnostics()['callback_count'],2)
        self.assertAlmostEqual(a.callback_diagnostics()['callback_worst']['seconds'],.03)
        self.assertGreater(a.callback_peak,1.)
