import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from audio_bank import QUALITY,active_patches,read_bank,pan_gains


class BankTests(unittest.TestCase):
    def test_resource_budget(self):
        self.assertLess(QUALITY["light"].voices,QUALITY["cinematic"].voices)
        self.assertLess(QUALITY["light"].preload,QUALITY["cinematic"].preload)
        self.assertEqual(QUALITY["light"].chorus,0)

    def test_only_requested_patches(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/"strings.sfz").write_text("<region> sample=*sine")
            (root/"bank.json").write_text(json.dumps({"sfz":{"48":{"path":"strings.sfz"},"49":{"path":"strings.sfz","pan":.5}}}))
            patches=read_bank(root/"bank.json")
            self.assertEqual(set(active_patches(patches,[48,0],1)),{48})
            with self.assertRaises(ValueError):
                active_patches(patches,[48,49],1)

    def test_reject_missing_sample_patch(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"bank.json"
            path.write_text('{"sfz":{"48":{"path":"missing.sfz"}}}')
            with self.assertRaises(ValueError):
                read_bank(path)

    def test_pan(self):
        self.assertEqual(pan_gains(0),(1,1))
        self.assertEqual(pan_gains(-1),(1,0))
        self.assertEqual(pan_gains(1),(0,1))


if __name__=="__main__":
    unittest.main()
