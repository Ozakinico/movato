import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from recording import Recorder,read_recording
from live_audio import Scheduler
from test_live import FakeSynth
from live_controls import Intent
from midi_io import read_midi

class RecorderTests(unittest.TestCase):
    def test_records_dispatched_not_cancelled_notes(self):
        r=Recorder();s=Scheduler(1000,[0],r);f=FakeSynth()
        s.note(10,.9,60,0,80)
        s.note(11,.5,64,0,80)
        s.note(None,.1,36,128,100)
        s.block(10,200,f,lambda *_:None)
        s.release()
        s.block(10.2,1000,f,lambda *_:None)
        r.drain()
        self.assertEqual({n.pitch for n in r.notes},{36,60})
        self.assertTrue(next(n for n in r.notes if n.pitch==36).locked)
        self.assertAlmostEqual(next(n for n in r.notes if n.pitch==60).duration,.2)
    def test_retrigger_is_separate_and_exportable(self):
        r=Recorder();s=Scheduler(1000,[0],r);f=FakeSynth()
        s.note(10,.5,60,0,80);s.note(10.2,.4,60,0,90)
        s.block(10,1000,f,lambda *_:None)
        r.observe(3,Intent(),"PERFORMING")
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"take"
            self.assertEqual(r.save(p),2)
            notes=read_recording(p.with_suffix(".json"))
            self.assertEqual(len(notes),2)
            self.assertLessEqual(notes[0].end,notes[1].start+1e-9)
            self.assertEqual(len(read_midi(p.with_suffix(".mid"))),2)
    def test_end_closes_active_without_fabricating_tail(self):
        r=Recorder();r.event(10,"on",0,60,90);r.event(10.25,"end",0,0)
        r.drain();self.assertAlmostEqual(r.notes[0].duration,.25)
