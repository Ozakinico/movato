import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import numpy as np
from study import plan,collect,aggregate,write_new,CONDITIONS,QUESTIONS
from guide import performance_panel
from live_controls import Intent
from summarize_live_perf import summarize

class StudyTests(unittest.TestCase):
    def test_counterbalanced_order_and_pseudonym_validation(self):
        self.assertEqual(plan('P01')['order'],['A','B'])
        self.assertEqual(plan('P02')['order'],['B','A'])
        with self.assertRaises(ValueError):plan('Alice')
        with self.assertRaises(ValueError):plan('P01',7)

    def test_pair_requires_actual_completed_matched_runs(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);d=plan('P01')
            for s in d['sessions']:
                s['completed']=True
                s['ratings']={q:4 if s['condition']=='A' else 6 for q in QUESTIONS}
            write_new(root/'P01'/'ratings.json',d)
            with self.assertRaises(FileExistsError):write_new(root/'P01'/'ratings.json',d)
            for k in 'AB':
                write_new(root/'P01'/(k+'-summary.json'),dict(preset=CONDITIONS[k],windows=24,trial_finished=True,
                    sessions=1,interruptions=0,errors=[],performance_seed=1042,configuration=dict(bpm=108,guided_trial=True,performance_ui=True),
                    median_rtf=.2 if k=='A' else .15))
            r=collect(root,'P01')
            self.assertEqual(r['problems'],[])
            a=aggregate([r])
            self.assertEqual(a['complete_pairs'],1)
            self.assertEqual(a['ratings']['agency']['median_B_minus_A'],2)
            self.assertAlmostEqual(a['metrics']['median_rtf']['median_B_minus_A'],-.05)
            p=root/'P01'/'B-summary.json'
            m=json.loads(p.read_text());m['performance_seed']=42;p.write_text(json.dumps(m))
            r=collect(root,'P01')
            self.assertTrue(r['problems'])
            self.assertEqual(aggregate([r])['complete_pairs'],0)

    def test_request_task_not_confused_with_playback(self):
        rows=[dict(event='configuration',schema=2,preset='expressive-m2'),
              dict(composer='neural-live',seed=1042),dict(phrase='fallback',origin=0)]
        for i,(a,b) in enumerate((('neutral','compact'),('compact','compact')),1):
            rows += [dict(neural_request=dict(seconds=4.,target=i*4,observed_trial_task=a),epoch=1,sequence=i,time=i*4-1),
                     dict(neural_inference=dict(rtf=.1,worker_seconds=.4,deadline_met=True),epoch=1,sequence=i,accepted=True),
                     dict(phrase='model',trial_task=b,request_epoch=1,sequence=i,origin=i*4)]
        s=summarize(rows)
        self.assertEqual(s['performance_seed'],1042)
        self.assertEqual(s['same_task_fraction'],.5)
        self.assertEqual(len(s['request_playback_task_pairs']),2)

    def test_hud_portrait_and_landscape(self):
        # CI has no camera/OpenCV requirement; verify layout calls using a minimal adapter.
        class CV:
            FONT_HERSHEY_SIMPLEX=0;LINE_AA=0;INTER_AREA=0
            @staticmethod
            def getTextSize(s,font,scale,thick):return ((round(len(s)*10*scale),12),0)
            @staticmethod
            def putText(*args):pass
            @staticmethod
            def circle(*args):pass
            @staticmethod
            def rectangle(*args):pass
        ctl=SimpleNamespace(state='STANDBY',intent=Intent())
        planner=SimpleNamespace(active_at=lambda _:None,model_phrases=0)
        for h,w in ((480,640),(480,360)):
            out=performance_panel(CV,np.zeros((h,w,3),dtype=np.uint8),ctl,planner,0.,False,
                tracked=False,usable=False,arms=0,model_status='loading',model_ready=False,guided=True)
            self.assertEqual(out.shape,(h+208,640,3))

    def test_japanese_trial_cues_preserve_task_ids(self):
        from live_preset import trial_task,trial_instruction,TRIAL_TASKS_JA
        for i in range(9):
            task=trial_task(i,8)
            localized=trial_instruction(task,'ja')
            self.assertEqual(localized[0],task[0])
            self.assertEqual(localized[1],TRIAL_TASKS_JA[task[0]])
            self.assertTrue(any(ord(ch)>127 for ch in localized[1]))
            self.assertEqual(trial_instruction(task,'en'),task)

    def test_japanese_hud_uses_unicode_renderer(self):
        from unittest.mock import patch
        class CV:
            LINE_AA=0
            @staticmethod
            def circle(*args):pass
            @staticmethod
            def rectangle(*args):pass
        ctl=SimpleNamespace(state='PERFORMING',intent=Intent())
        planner=SimpleNamespace(active_at=lambda _:None,model_phrases=0)
        with patch('ui_text.unicode_label') as draw:
            out=performance_panel(CV,np.zeros((480,640,3),dtype=np.uint8),ctl,planner,0.,False,
                tracked=False,usable=False,arms=0,model_status='model ready',model_ready=True,
                trial=('7/24','画面内で腕を左右に大きく広げ、戻す'),guided=True,japanese_font='test-font')
        labels=[call.args[1] for call in draw.call_args_list]
        self.assertIn('画面内で腕を左右に大きく広げ、戻す',labels)
        self.assertIn('両肩と手を画面内に戻す',labels)
        self.assertIn('強弱',labels)
        self.assertEqual(out.shape,(688,640,3))


    def test_large_preview_preserves_aspect_without_changing_input(self):
        class CV:
            FONT_HERSHEY_SIMPLEX=0;LINE_AA=0;INTER_AREA=0;INTER_LINEAR=1
            @staticmethod
            def getTextSize(s,font,scale,thick):return ((round(len(s)*10*scale),12),0)
            @staticmethod
            def putText(*args):pass
            @staticmethod
            def circle(*args):pass
            @staticmethod
            def rectangle(*args):pass
            @staticmethod
            def resize(image,size,interpolation):
                assert interpolation==CV.INTER_LINEAR
                return np.zeros((size[1],size[0],3),dtype=image.dtype)
        image=np.zeros((480,640,3),dtype=np.uint8)
        ctl=SimpleNamespace(state='STANDBY',intent=Intent())
        planner=SimpleNamespace(active_at=lambda _:None,model_phrases=0)
        out=performance_panel(CV,image,ctl,planner,0.,False,tracked=True,usable=True,arms=2,
            model_status='ready',model_ready=True,preview_width=960)
        self.assertEqual(image.shape,(480,640,3))
        self.assertEqual(out.shape,(720+208,960,3))
