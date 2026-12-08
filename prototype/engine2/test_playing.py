import unittest
from pathlib import Path
from events import Event
from live_controls import Intent
from audio_bank import Patch,read_bank
from playing import plan_playing,ExpressionThrottle
from live_audio import Scheduler
from test_live import FakeSynth
from tempfile import TemporaryDirectory
import json

class PlayingTests(unittest.TestCase):
    def setUp(self):
        self.patch=Patch(Path("dummy.sfz"),keyswitches={"sustain":24,"staccato":25,"pizzicato":26,"legato":27},
            default_style="sustain",playable=(48,88),expression_cc=(1,11))

    def test_short_strings_choose_real_supported_style(self):
        n=Event(0,.10,64,48,70)
        x=plan_playing([n],Intent(120,.2,.5,0,.9),{48:self.patch})[0]
        self.assertEqual(x.style,"pizzicato")
        self.assertEqual(x.note,n)

    def test_unsupported_style_uses_default(self):
        p=Patch(Path("dummy.sfz"),keyswitches={"sustain":24},default_style="sustain",playable=(48,88))
        x=plan_playing([Event(0,.1,64,48)],Intent(120,.9,.5,0,.9),{48:p})[0]
        self.assertEqual(x.style,"sustain")

    def test_locked_note_never_changed(self):
        n=Event(0,.4,60,48,90,True)
        self.assertEqual(plan_playing([n],Intent(120,.9,.5,0,.9),{48:self.patch})[0].note,n)
        with self.assertRaises(ValueError):
            plan_playing([Event(0,.4,24,48,90,True)],Intent(),{48:self.patch})

    def test_octave_fit_preserves_pitch_class(self):
        n=Event(0,.3,24,48)
        x=plan_playing([n],Intent(),{48:self.patch})[0].note
        self.assertEqual(x.pitch,48)

    def test_chord_same_style(self):
        notes=[Event(0,.2,60,48),Event(0,.7,64,48)]
        result=plan_playing(notes,Intent(120,.8,.5,0,.9),{48:self.patch})
        self.assertEqual(len({x.style for x in result}),1)

    def test_sf2_is_approximation(self):
        n=Event(0,.1,64,48)
        x=plan_playing([n],Intent(120,.8,.5,0,.9))[0]
        self.assertEqual(x.style,"staccato")
        self.assertLess(x.note.duration,n.duration)

    def test_cc_throttle(self):
        t=ExpressionThrottle()
        a=t.update(0,Intent(120,.1))
        self.assertIsNone(t.update(.05,Intent(120,.9)))
        b=t.update(.11,Intent(120,.9))
        self.assertTrue(b[0]>a[0] and b[0]<110)

    def test_manifest_disallows_musical_keyswitch(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            (p/"a.sfz").write_text("<region> sample=*sine")
            (p/"bank.json").write_text(json.dumps({"sfz":{"48":{"path":"a.sfz","playable":[48,88],"keyswitches":{"sustain":60},"default_style":"sustain"}}}))
            with self.assertRaises(ValueError):
                read_bank(p/"bank.json")

class ArtSynth(FakeSynth):
    def articulate(self,*args): self.calls.append(("art",*args))
    def cc(self,*args): self.calls.append(("cc",*args))

class RoutingTests(unittest.TestCase):
    def test_switch_precedes_note_and_defers_during_polyphony(self):
        s=Scheduler(1000,[48])
        f=ArtSynth()
        s.note(10,.2,60,48,90,"sustain")
        s.note(10.05,.1,64,48,90,"staccato")
        s.block(10,300,f,lambda *_:None)
        arts=[x for x in f.calls if x[0]=="art"]
        self.assertEqual(arts,[("art",0,"sustain",True),("art",0,"staccato",False)])
        self.assertEqual(f.calls[0][0],"art")

    def test_cc_excludes_drums(self):
        s=Scheduler(1000,[48])
        f=ArtSynth()
        s.expression(128,11,80)
        s.expression(48,11,80)
        s.block(10,10,f,lambda *_:None)
        self.assertEqual(f.calls,[("cc",0,11,80)])

if __name__=="__main__":
    unittest.main()
