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

    def test_restricted_projection_matches_full_head(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/"vendor"))
        from transformers import GPT2Config,GPT2LMHeadModel
        from anticipation.sample import SlotProjection,CachedDecoder
        from anticipation.vocab import VOCAB_SIZE,REST,NOTE_OFFSET
        model=GPT2LMHeadModel(GPT2Config(vocab_size=VOCAB_SIZE,n_positions=32,n_embd=16,n_layer=1,n_head=2)).eval()
        p=SlotProjection(model,{40,42})
        fast=CachedDecoder(model,p)
        slow=CachedDecoder(model)
        with torch.inference_mode():
            for slot,ids in enumerate(([1,2],[1,2,3],[1,2,3,4])):
                a=fast.logits(ids,slot)
                b=slow.logits(ids)
                self.assertTrue(torch.allclose(a[p.rows[slot]],b[p.rows[slot]],atol=1e-5,rtol=1e-4))
            self.assertEqual(len(p.rows[2]),257)
            self.assertTrue(torch.isneginf(a[NOTE_OFFSET+60]))
            self.assertTrue(torch.isfinite(a[REST]))

    def test_compact_guidance_matches_reference(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/"vendor"))
        from anticipation.sample import SlotProjection
        from anticipation.config import MAX_TIME,MAX_DUR,MAX_PITCH
        from anticipation.vocab import TIME_OFFSET,DUR_OFFSET,NOTE_OFFSET,REST,VOCAB_SIZE
        from guidance import SamplingGuidance
        programs=(40,42,128)
        rows=[torch.arange(MAX_TIME),torch.arange(DUR_OFFSET,DUR_OFFSET+MAX_DUR),
              torch.tensor([NOTE_OFFSET+p*MAX_PITCH+i for p in programs for i in range(MAX_PITCH)]+[REST])]
        history=[TIME_OFFSET+10,DUR_OFFSET+100,NOTE_OFFSET+40*128+60,
                 TIME_OFFSET+20,DUR_OFFSET+70,NOTE_OFFSET+42*128+65]
        prefix=[TIME_OFFSET+30,DUR_OFFSET+50]
        for profile in ("raw","calm","balanced","lead","drive"):
            g=SamplingGuidance(profile,108,programs,register=.6,articulation=.4,tension=.8,
                origin=.05,tonal=(0,"major"),density=.72,flow=.6,harmony=((0,4,7),),
                harmony_programs=(40,42),program_priors={40:(55,82,.1)})
            for offset in (0,5,15):
                for slot,r in enumerate(rows):
                    base=torch.linspace(-1,1,VOCAB_SIZE)
                    full=g(base.clone(),slot,offset,prefix[:slot],history)[r]
                    small=g.compact(base[r].clone(),slot,offset,prefix[:slot],history,programs)
                    self.assertTrue(torch.allclose(full,small,atol=1e-6,rtol=1e-5),(profile,offset,slot))

    def test_mps_compact_projection(self):
        if not torch.backends.mps.is_available():self.skipTest("requires Apple MPS")
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/"vendor"))
        from transformers import GPT2Config,GPT2LMHeadModel
        from anticipation.sample import SlotProjection,CachedDecoder
        from anticipation.vocab import VOCAB_SIZE
        model=GPT2LMHeadModel(GPT2Config(vocab_size=VOCAB_SIZE,n_positions=32,n_embd=16,n_layer=1,n_head=2)).eval().to("mps")
        p=SlotProjection(model,{40,42})
        fast,slow=CachedDecoder(model,p),CachedDecoder(model)
        with torch.inference_mode():
            for slot,ids in enumerate(([1,2],[1,2,3],[1,2,3,4])):
                a=fast.logits(ids,slot,compact=True).cpu()
                b=slow.logits(ids).cpu()[p.rows[slot]]
                self.assertTrue(torch.allclose(a,b,atol=1e-4,rtol=1e-3))

    def test_mlx_fixed_prefix_logits(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/"vendor"))
        try:import mlx.core as mx
        except ImportError:self.skipTest("optional MLX unavailable")
        from transformers import GPT2Config,GPT2LMHeadModel
        from anticipation.sample import SlotProjection,CachedDecoder
        from anticipation.vocab import VOCAB_SIZE
        from mlx_decoder import MLXDecoder
        config=GPT2Config(vocab_size=VOCAB_SIZE,n_positions=32,n_embd=64,n_layer=2,n_head=4,
                          activation_function="gelu_new",scale_attn_by_inverse_layer_idx=True)
        config._attn_implementation="eager"
        model=GPT2LMHeadModel(config).eval()
        with torch.inference_mode():
            for bits in (0,8,4):
                native=MLXDecoder(model,bits=bits)
                p=SlotProjection(native,{40,42})
                fast,slow=CachedDecoder(native,p),CachedDecoder(model)
                for slot,ids in enumerate(([1,2],[1,2,3],[1,2,3,4],[9,8,7])):
                    slot%=3
                    a=fast.logits(ids,slot,compact=True)
                    b=slow.logits(ids)[p.rows[slot]]
                    self.assertTrue(torch.isfinite(a).all())
                    if bits==0:self.assertTrue(torch.allclose(a,b,atol=2e-4,rtol=1e-3))

    def test_mlx_block_cache_matches_concat_across_growth_and_reset(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/"vendor"))
        try:import mlx.core as mx
        except ImportError:self.skipTest("optional MLX unavailable")
        from transformers import GPT2Config,GPT2LMHeadModel
        from mlx_decoder import MLXDecoder
        from anticipation.sample import CachedDecoder
        config=GPT2Config(vocab_size=128,n_positions=24,n_embd=32,n_layer=2,n_head=4,
                          activation_function="gelu_new",scale_attn_by_inverse_layer_idx=True)
        config._attn_implementation="eager"
        model=GPT2LMHeadModel(config).eval()
        a=MLXDecoder(model,cache_mode="concat")
        b=MLXDecoder(model,cache_mode="block",fused=True)
        b.cache_step=4
        da,db,ref=CachedDecoder(a),CachedDecoder(b),CachedDecoder(model)
        ids=[1,2,3]
        with torch.inference_mode():
            for suffix in ([4],[5],[6,7,8,9],[10],[11,12],[13]):
                ids+=suffix
                x,y,z=da.logits(ids),db.logits(ids),ref.logits(ids)
                self.assertTrue(torch.allclose(x,y,atol=2e-4,rtol=1e-3))
                self.assertTrue(torch.allclose(y,z,atol=2e-4,rtol=1e-3))
            ids=[7,8,9,10,11]
            self.assertTrue(torch.allclose(da.logits(ids),db.logits(ids),atol=2e-4,rtol=1e-3))
            self.assertEqual(db.past[0],len(ids))

    def test_dynamic_role_balance_compact_matches_reference(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/'vendor'))
        from guidance import SamplingGuidance
        from anticipation.vocab import NOTE_OFFSET,TIME_OFFSET,DUR_OFFSET,REST
        from live_context import role_targets
        programs=(40,42,48)
        guide=SamplingGuidance("balanced",108,programs,origin=1.,role_balance=2.,role_targets=role_targets(programs))
        hist=[TIME_OFFSET+20,DUR_OFFSET+5,NOTE_OFFSET+40*128+60]
        hist += [x for i in range(8) for x in (TIME_OFFSET+100+i*10,DUR_OFFSET+5,NOTE_OFFSET+48*128+60)]
        prefix=[TIME_OFFSET+190,DUR_OFFSET+20]
        a=guide(torch.zeros(REST+1),2,0,prefix,hist)
        b=guide.compact(torch.zeros(len(programs)*128+1),2,0,prefix,hist,programs)
        expected=torch.cat([a[NOTE_OFFSET+p*128:NOTE_OFFSET+(p+1)*128] for p in programs]+[a[REST:REST+1]])
        self.assertTrue(torch.allclose(expected,b))
        self.assertGreater(float(b[60]),float(b[256+60]))

    def test_mlx_batched_target_verification_matches_sequential(self):
        try:import mlx.core
        except ImportError:self.skipTest("optional MLX unavailable")
        from transformers import GPT2Config,GPT2LMHeadModel
        from mlx_decoder import MLXDecoder
        cfg=GPT2Config(vocab_size=128,n_positions=32,n_embd=32,n_layer=2,n_head=4,
                       activation_function='gelu_new',scale_attn_by_inverse_layer_idx=True)
        cfg._attn_implementation='eager'
        model=GPT2LMHeadModel(cfg).eval()
        m=MLXDecoder(model,cache_mode='block')
        m.cache_step=4
        prefix=[1,2,3];suffix=[4,5,6,7,8,9]
        rows=[tuple(range(i,i+10)) for i in range(len(suffix))]
        _,past=m.decode_logits(prefix,None)
        actual,past=m.verify_tokens(suffix,past,rows)
        _,p=m.decode_logits(prefix,None)
        for token,row,a in zip(suffix,rows,actual):
            b,p=m.decode_logits([token],p,row)
            self.assertTrue(torch.allclose(a,b,atol=2e-4,rtol=1e-3))
        self.assertEqual(past[0],p[0])

    def test_adaptive_role_mix_preserves_pitch_ratios_mass_and_masks(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/'vendor'))
        from guidance import SamplingGuidance
        from anticipation.vocab import TIME_OFFSET,NOTE_OFFSET,DUR_OFFSET,REST
        from live_context import role_targets
        programs=(40,42,48)
        guide=SamplingGuidance("balanced",108,programs,role_mix=.4,role_targets=role_targets(programs))
        h=[x for i in range(12) for x in (TIME_OFFSET+i*10,DUR_OFFSET+4,NOTE_OFFSET+48*128+60)]
        logits=torch.cat([torch.full((256,),-20.),torch.zeros(128),torch.tensor([2.])])
        logits[0]=-float('inf');logits[129]=1.;logits[130]=2.
        # Make both underrepresented voices highly unlikely before mixing.
        logits[129:131]-=25
        before=logits.clone()
        guide._role_mixture(logits,programs,h)
        self.assertTrue(torch.isneginf(logits[0]))
        self.assertEqual(float(logits[-1]),float(before[-1]))
        self.assertAlmostEqual(float(torch.logsumexp(logits[:-1],0)),float(torch.logsumexp(before[:-1],0)),places=5)
        self.assertAlmostEqual(float(logits[130]-logits[129]),float(before[130]-before[129]),places=5)
        self.assertGreater(float(logits[:128].logsumexp(0)),float(before[:128].logsumexp(0)))
        masked=before.clone();masked[:384]=-float('inf')
        guide._role_mixture(masked,programs,h)
        self.assertTrue(torch.equal(masked[:-1],torch.full((384,),-float('inf'))))

    def test_adaptive_guide_full_compact_equivalence(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/'vendor'))
        from guidance import SamplingGuidance
        from anticipation.vocab import NOTE_OFFSET,TIME_OFFSET,DUR_OFFSET,REST,VOCAB_SIZE
        from anticipation.config import MAX_TIME,MAX_DUR
        from live_context import role_targets
        programs=(40,42,48)
        g=SamplingGuidance("balanced",108,programs,role_mix=.4,phrase_shape=2.,role_targets=role_targets(programs),flow=.8)
        h=[x for i in range(12) for x in (TIME_OFFSET+i*3,DUR_OFFSET+2,NOTE_OFFSET+48*128+60)]
        prefix=[TIME_OFFSET+50,DUR_OFFSET+2]
        rows=[torch.arange(TIME_OFFSET,TIME_OFFSET+MAX_TIME),torch.arange(DUR_OFFSET,DUR_OFFSET+MAX_DUR),
            torch.tensor([NOTE_OFFSET+p*128+j for p in programs for j in range(128)]+[REST])]
        for slot,r in enumerate(rows):
            z=torch.linspace(-1,1,VOCAB_SIZE)
            a=g(z.clone(),slot,0,prefix[:slot],h)[r]
            b=g.compact(z[r].clone(),slot,0,prefix[:slot],h,programs)
            self.assertTrue(torch.allclose(a,b,atol=1e-5,rtol=1e-5),slot)
        d=torch.zeros(MAX_DUR)
        g._shape(d,1,0,prefix,h)
        self.assertLess(float(d[1]),float(d[20]))
        self.assertTrue(torch.isfinite(d).all())

    def test_speculative_residual_recovers_target_distribution(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/'vendor'))
        from anticipation.speculative import corrected_sample
        from unittest.mock import patch
        p=torch.tensor([.2,.5,.3]);q=torch.tensor([.8,.1,.1])
        with patch('torch.rand',return_value=torch.tensor(.01)):
            self.assertEqual(corrected_sample(p,q,0),(0,True))
        with patch('torch.rand',return_value=torch.tensor(.99)):
            for _ in range(20):
                token,accepted=corrected_sample(p,q,0)
                self.assertFalse(accepted);self.assertIn(token,(1,2))
        # Acceptance mass min(p,q) plus rejection residual is the target law.
        self.assertTrue(torch.allclose(torch.minimum(p,q)+(p-q).clamp_min(0),p))

    def test_native_speculation_rollback_and_accept(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/'vendor'))
        from anticipation.sample import CachedDecoder,SlotProjection
        from anticipation.vocab import DUR_OFFSET
        from types import SimpleNamespace
        class Fake:
            device='cpu';cache_mode='block'
            config=SimpleNamespace(vocab_size=55028)
            def decode_logits(self,ids,past,rows=None):
                state=list(past or [])+list(ids)
                return torch.zeros(len(rows)),state
            def verify_tokens(self,ids,past,rows):
                return [torch.zeros(len(r)) for r in rows],list(past)+list(ids)
            def truncate_cache(self,past,length):return past[:length]
        m=Fake();p=SlotProjection(m,{40,42});d=CachedDecoder(m,p,speculative=True)
        d.logits([1,2],0,compact=True)
        self.assertIsNotNone(d.verify_duration([1,2,3],5))
        self.assertEqual(d.prefix,[1,2,3,DUR_OFFSET+5])
        d.resolve_duration([1,2,3],False)
        self.assertEqual(d.past,[1,2,3])
        d.logits([1,2,3,DUR_OFFSET+6],2,compact=True)
        self.assertEqual(d.past,[1,2,3,DUR_OFFSET+6])
        d.verify_duration([1,2,3,DUR_OFFSET+6,7],8)
        d.resolve_duration([1,2,3,DUR_OFFSET+6,7],True)
        self.assertEqual(d.past[-1],DUR_OFFSET+8)
        self.assertEqual(d.draft_attempts,2);self.assertEqual(d.draft_accepted,1)

    def test_mlx_rollback_after_batched_verification(self):
        try:import mlx.core
        except ImportError:self.skipTest("optional MLX unavailable")
        from transformers import GPT2Config,GPT2LMHeadModel
        from mlx_decoder import MLXDecoder
        cfg=GPT2Config(vocab_size=128,n_positions=32,n_embd=32,n_layer=2,n_head=4)
        cfg._attn_implementation='eager'
        m=MLXDecoder(GPT2LMHeadModel(cfg).eval(),cache_mode='block')
        m.cache_step=4
        with torch.inference_mode():
            _,past=m.decode_logits([1,2,3],None)
            _,past=m.verify_tokens([4,5],past,[None,None])
            past=m.truncate_cache(past,4)
            got,past=m.decode_logits([9],past)
            expected,_=m.decode_logits([1,2,3,4,9],None)
            self.assertTrue(torch.allclose(got,expected,atol=2e-4,rtol=1e-3))
