"""Versioned, explicit live presets. No change to legacy CLI defaults."""
from dataclasses import asdict
from collections import Counter
import statistics

ADAPTIVE_SHAPE_M2=dict(neural_live=True,device='mlx',precision='float16',
    mlx_cache='block',mlx_fused=False,bits=0,mlx_quant_scope='all',
    context_mode='sketch',role_balance=2.,role_mix=0.,phrase_shape=2.,
    speculative_duration=False,bars=2,ensemble='chamber',
    free_generated_timing=True,continuous_intent=True,drums='off')
EXPRESSIVE_M2={**ADAPTIVE_SHAPE_M2,'independent_expression':True,'preload_sf2':True,
    'block':1024,'responsive_requests':True,'responsive_floor':.35,'expressive_render':True,
    'thematic_live':True,'role_seating':True}
EMBODIED_M2={**EXPRESSIVE_M2,'bars':1,'performer_touch':True,'responsive_floor':.25,
    'responsive_warmup':3,'responsive_min_seconds':.55,'register_voicing':True}
PRESETS={'adaptive-shape-m2':ADAPTIVE_SHAPE_M2,'expressive-m2':EXPRESSIVE_M2,'embodied-m2':EMBODIED_M2}

def parse_live_args(parser,argv=None):
    """Apply preset defaults before parsing explicit overrides."""
    import argparse
    probe=argparse.ArgumentParser(add_help=False)
    probe.add_argument('--preset',choices=tuple(PRESETS))
    selected,_=probe.parse_known_args(argv)
    if selected.preset:
        parser.set_defaults(**PRESETS[selected.preset])
    return parser.parse_args(argv)

def intent_snapshot(intent):
    return {**asdict(intent),'profile':intent.profile}

def intent_delta(requested,actual):
    keys=('energy','register','articulation','tension','density','flow','presence','swing')
    return {**{k:round(getattr(actual,k)-getattr(requested,k),6) for k in keys},
            'bpm':actual.bpm-requested.bpm,'profile_changed':requested.profile!=actual.profile}

def musical_metrics(notes,seconds,programs=()):
    notes=tuple(n for n in notes if n.program!=128 and not n.locked)
    counts=Counter(str(n.program) for n in notes)
    from live_music import unison_metrics
    return dict(**unison_metrics(notes,programs),velocity_min=min((n.velocity for n in notes),default=None),
        velocity_max=max((n.velocity for n in notes),default=None),notes=len(notes),programs=dict(counts),dominant_share=max(counts.values())/len(notes) if notes else None,
        notes_per_second=len(notes)/seconds if seconds>0 else None,
        median_duration_seconds=statistics.median(n.duration for n in notes) if notes else None,
        short_note_fraction=sum(round(n.duration*100)<5 for n in notes)/len(notes) if notes else None,
        mean_pitch=statistics.mean(n.pitch for n in notes) if notes else None)

# Prompts are experimental tasks, not automatic changes to Intent.
TRIAL_TASKS=(
    ('neutral','Natural movement'),
    ('compact','Small, smooth gestures'),
    ('broad','Wide, smooth gestures'),
    ('low','Hands lower; similar speed'),
    ('high','Hands higher; similar speed'),
    ('sharp','Clear, sharp gestures'),
    ('smooth','Continuous, smooth gestures'),
    ('free','Free musical expression'),
)

def trial_task(window,total):
    if total<=0:return None
    if window<=0:return 'startup','Prepare to perform'
    index=min(len(TRIAL_TASKS)-1,(window-1)*len(TRIAL_TASKS)//total)
    return TRIAL_TASKS[index]


# Keep task identifiers stable across languages for log aggregation.
TRIAL_TASKS_JA={
    'startup':'準備：両肩と両手が画面に入る位置に立つ',
    'neutral':'自然に、好きなように両手を動かす',
    'compact':'胸の前で小さく、ゆっくり滑らかに動かす',
    'broad':'画面内で腕を左右に大きく広げ、戻す',
    'low':'胸より低い位置で、手をゆっくり動かす',
    'high':'肩から顔の高さで、同じ速さで手を動かす',
    'sharp':'短くキビキビと、動きにメリハリをつける',
    'smooth':'止めずに、流れるように滑らかに動かす',
    'free':'自由に動いて音楽を表現する',
}
EMBODIED_TASKS_JA={**TRIAL_TASKS_JA,
    'neutral':'自然に動いて、音の強弱を感じる',
    'compact':'胸の前で小さく動く（静かな音）',
    'broad':'腕を大きく開いて戻す（強い音と弱い音）',
    'low':'手を胸より低くして、ゆっくり動く',
    'high':'手を顔の高さまで上げ、同じ速さで動く',
    'sharp':'腕を振って、打点で音にアクセントをつける',
    'smooth':'ゆっくり滑らかに、音をつなげるように動く',
    'free':'自由に演奏する：途中で動きを止め、また動かす',
}

def trial_instruction(task,language='en',*,embodied=False):
    if task is None:return None
    prompts=EMBODIED_TASKS_JA if embodied else TRIAL_TASKS_JA
    return (task[0],prompts[task[0]]) if language=='ja' else task
