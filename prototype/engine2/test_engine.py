import tempfile
import unittest
from pathlib import Path
from events import Event
from arrangement import arrange, collision_cost, peak_during, lead_program
from metrics import summarize
from performance import shape_performance, beat_accent
from export_take import save_take, audio_metrics
from guidance import SamplingGuidance, profile_spec
from track_plan import plans, context_events
from midi_io import write_midi, read_midi
from vendor.midigpt_controls import resolve_pitch_allow_set, pitch_shape_weight, rhythm_grid_weight


class EngineTests(unittest.TestCase):
    def test_invalid(self):
        with self.assertRaises(ValueError):
            Event(float("nan"),1,60,0)
    def test_locked_exact(self):
        locked=Event(.137,.479,61,0,93,True)
        duplicate=Event(.14,.4,61,0,72)
        self.assertEqual(arrange([duplicate],[locked]),[locked])
    def test_pad_shorter_and_quieter(self):
        n=Event(0,3,62,89,100)
        x=arrange([n],profile="drive")[0]
        self.assertLess(x.duration,1)
        self.assertLess(x.velocity,60)
    def test_close_low_notes(self):
        a=Event(0,1,43,32,90,True)
        b=Event(0,1,44,0,80)
        out=arrange([b],[a])
        self.assertIn(a,out)
        self.assertFalse(any(collision_cost(a,n)>2.4 for n in out if n!=a))
    def test_raw_keeps_dissonance(self):
        a=Event(0,1,43,32,90)
        b=Event(0,1,44,0,80)
        self.assertEqual(len(arrange([a,b],profile="raw")),2)
    def test_program_cap(self):
        notes=[Event(0,1,60,p) for p in range(10)]
        self.assertLessEqual(len({n.program for n in arrange(notes,max_programs=3)}),3)
    def test_drums_preserved(self):
        n=Event(0,.1,36,128,112,True)
        self.assertEqual(arrange([], [n]),[n])
    def test_midi_roundtrip(self):
        notes=[Event(.137,.479,61,0,93),Event(.24,.08,36,128,110)]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.mid"
            write_midi(path,notes,108)
            out=read_midi(path)
            self.assertEqual(len(out),len(notes))
            for a,b in zip(notes,out):
                self.assertEqual((a.pitch,a.program,a.velocity),(b.pitch,b.program,b.velocity))
                self.assertAlmostEqual(a.start,b.start,places=3)
                self.assertAlmostEqual(a.duration,b.duration,places=3)
    def test_iterator(self):
        notes=(Event(i, .1,60,0) for i in range(4))
        self.assertEqual(len(arrange(notes,profile="raw")),4)
    def test_near_overlap_is_not_exported(self):
        notes=[Event(0,.5,60,0),Event(.496,.1,60,0)]
        self.assertEqual(len(arrange(notes,profile="raw")),1)
    def test_midi_rejects_ambiguous_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_midi(Path(tmp)/"bad.mid",[Event(0,1,60,0),Event(.5,1,60,0)])
    def test_invalid_pitch_type(self):
        with self.assertRaises(ValueError):
            Event(0,1,60.5,0)
    def test_profile_differences(self):
        self.assertIsNone(profile_spec("raw"))
        self.assertGreater(profile_spec("calm")["duration"],profile_spec("drive")["duration"])
        self.assertNotEqual(profile_spec("calm")["grid"],profile_spec("drive")["grid"])
    def test_guide_invalid_program(self):
        with self.assertRaises(ValueError):
            SamplingGuidance("drive",108,[129])
    def test_guide_empty_pitch(self):
        with self.assertRaises(ValueError):
            SamplingGuidance("drive",108,pitch_mask={"pitches":[]})
    def test_track_plan(self):
        p=plans([0,32,48,0])
        self.assertEqual([x.program for x in p],[0,32,48])
        self.assertEqual(p[1].max_polyphony,1)
        self.assertEqual(p[2].max_polyphony,3)
    def test_context_does_not_mutate(self):
        n=Event(1.9,.4,60,0,99,True)
        self.assertEqual(context_events([n],4,120),[(0,0,1824,96,60,99)])
        self.assertEqual(n.duration,.4)
    def test_context_ignores_drum_for_model_only(self):
        self.assertEqual(context_events([Event(0,.1,36,128)],4,120),[])
    def test_true_concurrency(self):
        c=Event(0,2,70,0)
        others=[Event(0,1,50,32),Event(1,1,53,32)]
        self.assertEqual(peak_during(c,others),1)
    def test_foreground_priority(self):
        melody=[Event(i*.25,.20,70+i,0,90) for i in range(4)]
        pad=[Event(0,2,55,89,110),Event(0,2,58,89,110)]
        out=arrange(pad+melody,profile="drive")
        self.assertEqual(lead_program(out),0)
        self.assertEqual([n.pitch for n in out if n.program==0],[n.pitch for n in melody])
    def test_metrics(self):
        a=Event(0,1,43,32)
        b=Event(.5,1,44,0)
        m=summarize([a,b])
        self.assertEqual(m["peak_polyphony"],2)
        self.assertAlmostEqual(m["low_collision_pair_seconds"],.5)
    def test_performance_lock_and_timing(self):
        locked=Event(.125,.3,61,0,101,True)
        free=Event(.25,.15,70,0,80)
        out=shape_performance([locked,free],120,"drive")
        self.assertIn(locked,out)
        self.assertEqual(out[1].start,free.start)
    def test_performance_raw(self):
        n=Event(.25,.15,70,0,80)
        self.assertEqual(shape_performance([n],120,"raw",.2),[n])
    def test_explicit_swing(self):
        n=Event(.25,.1,70,0,80)
        out=shape_performance([n],120,"drive",.2)
        self.assertAlmostEqual(out[0].start,.35)
    def test_swing_does_not_overlap_same_note(self):
        notes=[Event(.25,.15,70,0,80),Event(.41,.1,70,0,80,True)]
        out=shape_performance(notes,120,"drive",.2)
        self.assertEqual(out[0].start,.25)
    def test_accent_contrast(self):
        self.assertGreater(beat_accent(.25,120,"drive")-beat_accent(.125,120,"drive"),beat_accent(.25,120,"calm")-beat_accent(.125,120,"calm"))
    def test_save_take(self):
        import json
        locked=Event(.137,.479,61,0,93,True)
        raw=[Event(.2,.3,72,48,70)]
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/"take"
            log=save_take(base,raw,[locked],108,"calm",0.,{"seed":1})
            self.assertTrue(base.with_suffix(".mid").exists())
            self.assertTrue(base.with_suffix(".raw.mid").exists())
            self.assertEqual(log["metrics"]["arranged"]["locked_notes"],1)
            self.assertEqual(json.loads(base.with_suffix(".json").read_text())["seed"],1)
    def test_audio_metrics(self):
        import wave,struct
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.wav"
            with wave.open(str(path),"wb") as f:
                f.setnchannels(1);f.setsampwidth(2);f.setframerate(8000)
                f.writeframes(struct.pack("<4h",0,16384,-16384,32767))
            m=audio_metrics(path)
            self.assertGreater(m["peak"],.99)
            self.assertEqual(m["clipped_fraction"],.25)
    def test_pitch_mask(self):
        allowed=resolve_pitch_allow_set({"scale":"major","root":0})
        self.assertIn(60,allowed)
        self.assertNotIn(61,allowed)
    def test_pitch_shape(self):
        shape={"type":"normal","mean":60,"std":12}
        self.assertGreater(pitch_shape_weight(shape,60),pitch_shape_weight(shape,84))
    def test_rhythm_soft_grid(self):
        grid={"unit":"eighth","strength":.6}
        self.assertEqual(rhythm_grid_weight(grid,12,6),1.)
        self.assertAlmostEqual(rhythm_grid_weight(grid,12,5),.4)


if __name__=="__main__":
    unittest.main()
