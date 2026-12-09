"""Actual checkpoint continuation smoke; no camera or soundcard needed."""
import json,time
from dataclasses import asdict,replace
from models import Anticipatory
from events import Event
from live_controls import Intent
from live_plan import Planner
from live import generate

start=time.monotonic()
model=Anticipatory()
load=time.monotonic()-start
p=Planner()
v=Intent(120.,.45,.5)
p.begin(10)
# Known original test phrase, not a claim of user performance or model output.
p.take(10,v,lambda *_:[Event(0,.4,60,0),Event(.5,.4,64,0),Event(1,.4,67,0)])
p.direct_hit(11.,38,100)
p.take(12,v,lambda *_:[Event(0,.4,65,0)])
req=p.request(v)
req=replace(req,theme=(Event(0,.25,60,0),Event(.5,.25,64,0),Event(1,.25,67,0)),tonal=(0,'major'),harmony=((0,4,7),(5,9,0)))
p.pending=req
t=time.monotonic()
notes=generate(model,req,42,(0,32,24))
elapsed=time.monotonic()-t
assert notes and all(0<=n.start<req.seconds and n.program in (0,32,24) for n in notes)
assert all(any(n.pitch==t.pitch and n.program==t.program and abs(n.start-t.start)<1e-8 for n in notes) for t in req.theme)
assert p.complete(req,notes)
phrase=p.take(14,v,lambda *_:[])
assert phrase.source=="model"
print(json.dumps({"model":model.revision,"history_seconds":req.history_seconds,
 "history_notes":len(req.history),"generation_seconds":elapsed,"load_seconds":load,
 "phrase_seconds":phrase.seconds,"model_notes":len(phrase.notes),
 "source":phrase.source,"theme_notes":len(req.theme)},indent=2))

# Also exercise the new live neural-idea path with the actual checkpoint.
from live import generate_ideas
from coherent import Composer
c=Composer(42,(0,32,24),120)
req2=replace(req,theme=(),harmony=(),tonal=c.tonal())
ideas=generate_ideas(model,req2,43,(0,32,24))
assert all(n.program==0 for n in ideas)
mixed=c.compose(v,1,ideas)
assert mixed and all(n.pitch%12 in c.scale for n in mixed)
print(json.dumps({"idea_notes":len(ideas),"used_model":c.used_model,"coherent_notes":len(mixed)}))
