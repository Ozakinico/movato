import unittest
from events import Event
from score_core import Meter,PPQ,sounding
from tonal_score import Key
from expectant_score import MusicalIntent
from neural_director import DirectorConfig,compose_directed,history_for,slice_controls,extract_theme
from neural_score import to_score

class FakeModel:
    def __init__(self):self.calls=[]
    def generate(self,seconds,seed,**kw):
        self.calls.append((seconds,kw))
        beat=60/kw['bpm'];p=kw['programs'][0]
        # A held note crossing the commit boundary is possible.
        ns=[]
        for i in range(int(seconds/beat)):
            pitch=(67+i%4) if p==40 else (43+i%3) if p==42 else (55+i%5)
            ns.append(Event(i*beat,min(beat*.8,seconds-i*beat),pitch,p))
        return ns

class DirectorTests(unittest.TestCase):
    def test_staged_generation_and_actual_context(self):
        m=FakeModel();p=MusicalIntent()
        notes,r=compose_directed(m,8,120,Meter(),Key(),(40,42,48,73),(p,)*8,42,DirectorConfig(2,1,1.))
        self.assertEqual(m.calls[0][1]['programs'],(40,))
        self.assertEqual(m.calls[1][1]['programs'],(42,))
        self.assertTrue(m.calls[1][1]['locked'])
        self.assertEqual(m.calls[2][1]['programs'],(48,73))
        self.assertTrue(any(n.program==42 for n in m.calls[2][1]['locked']))
        self.assertTrue(any(kw['history'] for _,kw in m.calls[3:]))
        self.assertTrue(all(s+kw['history_seconds']<=30 for s,kw in m.calls))
        self.assertTrue(r['theme'])
        self.assertGreater(sum(w['recalled_notes'] for w in r['windows']),0)
        self.assertEqual({n.program for n in notes},{40,42,48})
        score,diag=to_score(notes,8,120,Meter(),Key(),(40,42,48,73))
        self.assertEqual(diag['pitch_changes'],0)
        self.assertTrue(all(n.end<=score.ticks for v in score.voices for n in v.symbols))
    def test_boundary_context_does_not_mutate_source(self):
        n=Event(3.,2.,64,40)
        self.assertEqual(slice_controls((n,),4.,6.)[0].duration,1.)
        h=history_for((n,),4.,2.)[0]
        self.assertEqual((h.start,h.duration),(1.,1.))
        self.assertEqual(n.end,5.)
    def test_carry_is_not_retriggered(self):
        class Crossing:
            def generate(self,seconds,seed,**kw):
                p=kw['programs'][0]
                if p==40:
                    return [Event(0,.5,64,p),Event(1,.5,65,p),Event(3.5,min(1.,seconds-3.5),67,p)]
                return [Event(0,.5,48,p)]
        p=MusicalIntent()
        notes,r=compose_directed(Crossing(),4,120,Meter(),Key(),(40,42,48),(p,)*4,7,DirectorConfig(2,1,0.,True,1.))
        lead=[n for n in notes if n.program==40]
        self.assertTrue(any(n.start<4<n.end for n in lead))
        self.assertFalse(any(n.start==4 for n in lead))
        self.assertGreater(r['windows'][1]['carried_lead_notes'],0)
    def test_theme_uses_existing_pitches_and_rhythm(self):
        ns=[Event(i*.5,.4,60+i,40) for i in range(5)]
        theme=extract_theme(ns,2.)
        self.assertTrue(theme)
        self.assertTrue(all(n.pitch in {x.pitch for x in ns} for n in theme))

    def test_candidate_overlap_ranking(self):
        from neural_director import accompaniment_cost
        p=MusicalIntent()
        lead=(Event(0,1,67,40),Event(1,1,69,40))
        masked=(Event(0,1,66,48),Event(1,1,68,48))
        space=(Event(0,1,55,48),Event(1,1,57,48))
        a,_=accompaniment_cost(masked,lead,(48,),(40,42,48),2,120,p)
        b,_=accompaniment_cost(space,lead,(48,),(40,42,48),2,120,p)
        self.assertLess(b,a)
    def test_empty_bass_retries_without_synthetic_fallback(self):
        class MissingBass(FakeModel):
            def generate(self,seconds,seed,**kw):
                if kw['programs']==(42,):
                    self.calls.append((seconds,kw))
                    return []
                return super().generate(seconds,seed,**kw)
        m=MissingBass();p=MusicalIntent()
        notes,r=compose_directed(m,2,120,Meter(),Key(),(40,42,48),(p,)*2,42,DirectorConfig(2,1,0.))
        self.assertEqual(sum(kw['programs']==(42,) for _,kw in m.calls),2)
        self.assertFalse(any(n.program==42 for n in notes))
        self.assertEqual(r['windows'][0]['stages'][0]['committed'],0)
