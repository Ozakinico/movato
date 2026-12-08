import unittest
try:
    import torch
    import tqdm
except ImportError:
    torch=None


@unittest.skipIf(torch is None, "optional torch inference dependencies unavailable")
class SamplingTests(unittest.TestCase):
    def test_cache_reuses_exact_prefix_and_resets_on_rebase(self):
        import sys
        from pathlib import Path
        from types import SimpleNamespace
        sys.path.insert(0,str(Path(__file__).parent/"vendor"))
        from anticipation.sample import CachedDecoder

        class Fake:
            device="cpu"
            def __init__(self):
                self.lengths=[]
            def __call__(self,tokens,past_key_values=None,use_cache=True):
                self.lengths.append(tokens.shape[1])
                seen=tuple(past_key_values or ())+tuple(tokens[0].tolist())
                return SimpleNamespace(logits=torch.tensor([[[float(sum(seen))]]]),past_key_values=seen)
        model=Fake()
        dec=CachedDecoder(model)
        self.assertEqual(dec.logits([1,2]).item(),3)
        self.assertEqual(dec.logits([1,2,3]).item(),6)
        self.assertEqual(dec.logits([2,3,4]).item(),9)
        self.assertEqual(model.lengths,[2,1,3])

    def test_polyphony_masks_pitched_but_not_rest(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/"vendor"))
        from anticipation.vocab import TIME_OFFSET,DUR_OFFSET,NOTE_OFFSET,REST
        from guidance import SamplingGuidance
        history=[]
        for pitch in (60,64,67):
            history.extend([TIME_OFFSET,DUR_OFFSET+50,NOTE_OFFSET+pitch])
        scores=torch.zeros(REST+1)
        out=SamplingGuidance("calm",108)(scores,2,0,[TIME_OFFSET+10,DUR_OFFSET+20],history)
        self.assertTrue(torch.isneginf(out[NOTE_OFFSET+72]))
        self.assertTrue(torch.isfinite(out[REST]))

    def test_raw_does_not_apply_polyphony_limit(self):
        from guidance import SamplingGuidance
        x=torch.zeros(12)
        self.assertTrue(torch.equal(x,SamplingGuidance("raw",108)(x.clone(),0,0,[],[])))

    def test_duplicate_active_note_mask(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/"vendor"))
        from anticipation.vocab import TIME_OFFSET,DUR_OFFSET,NOTE_OFFSET,REST
        from guidance import SamplingGuidance
        history=[TIME_OFFSET,DUR_OFFSET+50,NOTE_OFFSET+60]
        out=SamplingGuidance("balanced",108)(torch.zeros(REST+1),2,0,[TIME_OFFSET+10,DUR_OFFSET+20],history)
        self.assertTrue(torch.isneginf(out[NOTE_OFFSET+60]))
        self.assertTrue(torch.isfinite(out[NOTE_OFFSET+64]))
