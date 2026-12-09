"""Low-cost, body-relative movement features and conservative musical intent.
No facial emotion inference, camera background analysis, or tempo inference
from generic movement. All measurements are proxies, not physical forces.
"""
from dataclasses import dataclass,replace
import math
from motion import Euro
from live_controls import clamp

@dataclass(frozen=True)
class Sample:
    left: tuple
    right: tuple
    openness: float|None=None

@dataclass(frozen=True)
class Features:
    spread: float
    height: float
    speed: float
    sharpness: float
    activity: float
    openness: float|None

def body_sample(lm,aspect,hands):
    """Shoulder-relative 2D coordinates; reject short/foreshortened baselines."""
    if not lm or len(lm)<17:
        return None
    ids=(11,12,15,16)
    if any(lm[i].visibility<.65 or not math.isfinite(lm[i].x) or not math.isfinite(lm[i].y) for i in ids):
        return None
    pts={i:(lm[i].x*aspect,lm[i].y) for i in ids}
    a,b=pts[11],pts[12]
    scale=math.dist(a,b)
    if scale<.08:
        return None
    center=((a[0]+b[0])/2,(a[1]+b[1])/2)
    # Local torso axes follow shoulder tilt. Choose the downward normal.
    ux,uy=(b[0]-a[0])/scale,(b[1]-a[1])/scale
    if ux<0: ux,uy=-ux,-uy
    vx,vy=-uy,ux
    def project(p):
        x,y=p[0]-center[0],p[1]-center[1]
        return ((x*ux+y*uy)/scale,(x*vx+y*vy)/scale)
    left,right=project(pts[15]),project(pts[16])
    if max(abs(v) for p in (left,right) for v in p)>5:
        return None
    openness=sum(h.openness for h in hands.values())/2 if len(hands)==2 else None
    return Sample(left,right,openness)

class ExpressionReader:
    """Independent fast/slow features. Dropouts and explicit strokes are excluded.
    A returning track needs fresh consecutive observations before changing intent.
    """
    def __init__(self):
        self.reset()
    def reset(self):
        self.filters=[Euro() for _ in range(4)]
        self.last=None
        self.velocity=None
        self.speed=0.
        self.sharpness=0.
        self.activity=0.
        self.valid_since=None
        self.features=None
    def update(self,now,sample,excluded=False):
        if sample is None or excluded:
            self.reset()
            return None
        if self.last is not None and not .008<=now-self.last[0]<=.25:
            self.reset()
        coords=tuple(f.update(now,x) for f,x in zip(self.filters,(*sample.left,*sample.right)))
        if self.last is None:
            self.last=(now,coords)
            self.valid_since=now
            return None
        dt=now-self.last[0]
        old=self.last[1]
        self.last=(now,coords)
        velocity=tuple((a-b)/dt for a,b in zip(coords,old))
        magnitude=(math.hypot(*velocity[:2])+math.hypot(*velocity[2:]))/2
        if magnitude>12:
            self.reset()
            return None
        sharp=0.
        if self.velocity is not None:
            accel=math.sqrt(sum((a-b)**2 for a,b in zip(velocity,self.velocity))/2)/dt
            # Normalize by speed so slow deliberate curves are not treated as accents.
            sharp=clamp((accel-2.)/(22.+8*magnitude))*clamp(magnitude/.5)
        self.velocity=velocity
        def blend(old,new,tau):
            return old+(new-old)*(1-math.exp(-dt/tau))
        self.speed=blend(self.speed,magnitude,.30)
        self.sharpness=blend(self.sharpness,sharp,.55)
        self.activity=blend(self.activity,clamp((magnitude-.08)/1.8),.85)
        spread=clamp((abs(coords[0]-coords[2])-.65)/2.2)
        height=clamp(.5-(coords[1]+coords[3])*.25)
        if now-self.valid_since<.22:
            return None
        self.features=Features(spread,height,self.speed,self.sharpness,self.activity,sample.openness)
        return self.features

def targets(features):
    """Movement-to-music hypotheses. Density, dynamics and tension are distinct."""
    f=features
    speed=clamp(f.speed/2.4)
    openness=f.openness
    result={
        "energy":clamp(.12+.48*f.spread+.40*speed),
        "register":f.height,
        "density":clamp(.15+.68*f.activity+.17*f.spread),
        "flow":clamp(.75-.65*f.sharpness+.12*f.activity),
        "articulation":clamp(.18+.64*f.sharpness+.18*speed),
        "tension":clamp(.30+.46*f.sharpness+.18*speed),
    }
    if openness is not None:
        result["articulation"]=clamp(.72*result["articulation"]+.28*(1-openness))
        result["tension"]=clamp(result["tension"]+.12*(.5-openness))
    return result

class IntentFollower:
    def __init__(self):
        self.reset()
    def reset(self):
        self.last=None
    def update(self,now,intent,features):
        if features is None:
            self.last=None
            return intent
        dt=.033 if self.last is None else min(.15,max(0.,now-self.last))
        self.last=now
        taus={"energy":.32,"register":.30,"density":.65,"flow":.55,"articulation":.40,"tension":.95}
        vals={}
        for name,value in targets(features).items():
            old=getattr(intent,name)
            if abs(value-old)>.025:
                vals[name]=old+(value-old)*(1-math.exp(-dt/taus[name]))
        return replace(intent,**vals)


def expression_blocked(now,direct_hold_until,gesture=(),melody=False):
    """A short pause for direct input, not for ordinary conducting or a merely
    armed ending posture. Ending transitions are handled by Session."""
    return bool(gesture) or melody or now<direct_hold_until
