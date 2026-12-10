"""Deadline-bounded joint neural continuation for the live worker.

The quality Director remains offline. Here one inference pass produces all
selected roles, with no candidate search or per-role serial inference.
"""
from dataclasses import replace
import time
from neural_score import clean_raw,role_priors

def generate_live(model,req,seed,programs,deadline,cancelled=None):
    started=time.monotonic()
    v=req.intent
    raw=model.generate(req.seconds,seed,programs=programs,profile=v.profile,bpm=v.bpm,
        tonal=req.tonal,history=req.history,history_seconds=req.history_seconds,
        register=v.register,articulation=v.articulation,tension=v.tension,density=v.density,flow=v.flow,
        program_priors=role_priors(programs),max_events=256,fast=True,deadline=deadline,cancelled=cancelled)
    stats=dict(getattr(model,'last_stats',{}))
    stats['deadline_margin_seconds']=deadline-time.monotonic()
    stats['deadline_met']=stats['deadline_margin_seconds']>=0
    stats['rtf']=stats.get('seconds',0.)/req.seconds
    stats['requested_sequence']=req.sequence
    stats['worker_seconds']=time.monotonic()-started
    # An incomplete decoding must not masquerade as a completed musical phrase.
    if stats.get('stop')!='horizon' or not stats['deadline_met'] or (cancelled and cancelled()):
        return (),stats
    notes,edits=clean_raw(tuple(n for n in raw if not n.locked),req.seconds,programs)
    stats['cleanup']=edits
    stats['deadline_margin_seconds']=deadline-time.monotonic()
    stats['deadline_met']=stats['deadline_margin_seconds']>=0
    stats['worker_seconds']=time.monotonic()-started
    if not stats['deadline_met'] or (cancelled and cancelled()):return (),stats
    return notes,stats

def bridge(phrase,intent,bars,programs):
    """Bounded musical continuation on missed deadlines, not AI success.
    Reuse only accompaniment already scheduled by this session. Human notes
    and automatic drums are never replayed. Dynamics remain controllable."""
    if phrase is None or phrase.seconds<=0:return ()
    ratio=bars*240/intent.bpm/phrase.seconds
    return tuple(replace(n,start=n.start*ratio,duration=min(n.duration,phrase.seconds-n.start)*ratio)
        for n in phrase.notes if not n.locked and n.program in programs and n.start<phrase.seconds)
