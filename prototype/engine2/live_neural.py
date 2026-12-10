"""Deadline-bounded joint neural continuation for the live worker.

The quality Director remains offline. Here one inference pass produces all
selected roles, with no candidate search or per-role serial inference.
"""
from dataclasses import replace
import time
from neural_score import clean_raw,role_priors
from live_context import sketch,context_stats,role_targets

def generate_live(model,req,seed,programs,deadline,cancelled=None,*,context_mode='rolling',balance=0.,role_mix=0.,phrase_shape=0.,speculative=False):
    started=time.monotonic()
    v=req.intent
    if context_mode not in ('rolling','sketch'):raise ValueError('invalid context mode')
    history=sketch(req.history,req.history_seconds,v.bpm,programs,v.density) if context_mode=='sketch' else req.history
    motif=tuple(replace(n,locked=True) for n in req.theme if n.program in programs and not n.locked and n.end<=req.seconds+1e-8)
    # In a one-bar window, reserve room for the model to answer the motif.
    # Never truncate a subject to a single unrecognizable note.
    if req.seconds*v.bpm/60<=4.01 and motif:
        prefix=tuple(n for n in motif if n.end<=req.seconds*.65)
        motif=prefix if len(prefix)>=3 else ()
    # Internal motifs are model controls, not human input. Existing empty
    # generation rejection remains in force even on a theme-return phrase.
    options=dict(locked=motif,harmony=req.harmony,harmony_programs=programs[1:3]) if motif or req.harmony else {}
    raw=model.generate(req.seconds,seed,programs=programs,profile=v.profile,bpm=v.bpm,**options,
        tonal=req.tonal,history=history,history_seconds=req.history_seconds,
        register=v.register,articulation=v.articulation,tension=v.tension,density=v.density,flow=v.flow,
        program_priors=role_priors(programs),max_events=256,role_balance=balance,role_targets=role_targets(programs) if balance or role_mix else None,role_mix=role_mix,phrase_shape=phrase_shape,speculative=speculative,fast=True,deadline=deadline,cancelled=cancelled)
    stats=dict(getattr(model,'last_stats',{}))
    stats['deadline_margin_seconds']=deadline-time.monotonic()
    stats['deadline_met']=stats['deadline_margin_seconds']>=0
    stats['rtf']=stats.get('seconds',0.)/req.seconds
    stats['requested_sequence']=req.sequence
    stats['context_mode']=context_mode
    stats['role_balance']=balance
    stats['role_mix']=role_mix
    stats['phrase_shape']=phrase_shape
    stats['speculative']=speculative
    stats['conditioning']=context_stats(history)
    stats['worker_seconds']=time.monotonic()-started
    # An incomplete decoding must not masquerade as a completed musical phrase.
    if stats.get('stop')!='horizon' or not stats['deadline_met'] or (cancelled and cancelled()):
        return (),stats
    generated=tuple(n for n in raw if not n.locked)
    notes,edits=clean_raw(generated+motif,req.seconds,programs)
    stats['theme_conditioned_notes']=len(motif)
    stats['new_generated_notes']=sum(not n.locked for n in notes)
    notes=tuple(replace(n,locked=False) if n.locked else n for n in notes)
    stats['cleanup']=edits
    stats['deadline_margin_seconds']=deadline-time.monotonic()
    stats['deadline_met']=stats['deadline_margin_seconds']>=0
    stats['worker_seconds']=time.monotonic()-started
    if not stats['new_generated_notes'] or not stats['deadline_met'] or (cancelled and cancelled()):return (),stats
    return notes,stats

def bridge(phrase,intent,bars,programs):
    """Bounded musical continuation on missed deadlines, not AI success.
    Reuse only accompaniment already scheduled by this session. Human notes
    and automatic drums are never replayed. Dynamics remain controllable."""
    if phrase is None or phrase.seconds<=0:return ()
    ratio=bars*240/intent.bpm/phrase.seconds
    return tuple(replace(n,start=n.start*ratio,duration=min(n.duration,phrase.seconds-n.start)*ratio)
        for n in phrase.notes if not n.locked and n.program in programs and n.start<phrase.seconds)
