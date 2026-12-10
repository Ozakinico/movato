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
    left: tuple|None
    right: tuple|None
    openness: float|None=None
    reach: float|None=None
    extension: float|None=None
    palm_turn: float|None=None

@dataclass(frozen=True)
class Features:
    spread: float|None
    height: float
    speed: float
    sharpness: float
    activity: float
    openness: float|None
    reach: float|None=None
    extension: float|None=None
    palm_turn: float|None=None

def body_sample(lm,aspect,hands,allow_partial=False,*,shoulder_visibility=.65,wrist_visibility=.65):
    """Shoulder-relative 2D coordinates; reject short/foreshortened baselines."""
    if not lm or len(lm)<17:
        return None
    valid=lambda i: lm[i].visibility>=(shoulder_visibility if i in (11,12) else wrist_visibility) and math.isfinite(lm[i].x) and math.isfinite(lm[i].y)
    if not all(valid(i) for i in (11,12)): return None
    pts={i:(lm[i].x*aspect,lm[i].y) for i in (11,12,15,16) if valid(i)}
    if not allow_partial and not all(i in pts for i in (15,16)): return None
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
    def hand_point(i):
        if i not in pts: return None
        p=project(pts[i])
        return p if max(map(abs,p))<=5 else None
    left,right=hand_point(15),hand_point(16)
    if left is None and right is None or (not allow_partial and (left is None or right is None)): return None
    visible=[hands[n].openness for n,p in (('left',left),('right',right)) if p is not None and n in hands]
    openness=sum(visible)/len(visible) if visible else None
    # Depth is only a relative monocular cue: use shoulder-relative z,
    # never metric distance or a standalone gesture trigger.
    reaches=[];extensions=[]
    for i,j,k,p in ((11,13,15,left),(12,14,16,right)):
        if p is None: continue
        z0,z1=getattr(lm[i],"z",None),getattr(lm[k],"z",None)
        if z0 is not None and z1 is not None and math.isfinite(z0) and math.isfinite(z1):
            value=(z0-z1)*aspect/scale
            if abs(value)<=4: reaches.append(clamp(.5+value*.3))
        if valid(j):
            sh=pts[i];el=(lm[j].x*aspect,lm[j].y);wr=pts[k]
            length=math.dist(sh,el)+math.dist(el,wr)
            if length>.1*scale:
                extensions.append(clamp(math.dist(sh,wr)/length))
    turns=[h.palm_turn for n,h in hands.items() if getattr(h,'palm_turn',None) is not None
           and ((n=='left' and left is not None) or (n=='right' and right is not None))]
    avg=lambda v: sum(v)/len(v) if v else None
    return Sample(left,right,openness,avg(reaches),avg(extensions),avg(turns))

class ExpressionReader:
    """Independent fast/slow features. Dropouts and explicit strokes are excluded.
    A returning track needs fresh consecutive observations before changing intent.
    """
    def __init__(self,sensitivity=1.,warmup=.22):
        if not .5<=sensitivity<=2: raise ValueError('sensitivity must be .5–2')
        self.sensitivity=sensitivity
        self.warmup=warmup
        self.reset()
    def reset(self):
        self.mask=None
        self.filters=[Euro() for _ in range(4)]
        self.last=None
        self.velocity=None
        self.speed=0.
        self.sharpness=0.
        self.activity=0.
        self.valid_since=None
        self.features=None
        self.extra={}
    def update(self,now,sample,excluded=False):
        if sample is None or excluded:
            self.reset()
            return None
        if self.last is not None and not .008<=now-self.last[0]<=.25:
            self.reset()
        mask=tuple(p is not None for p in (sample.left,sample.right))
        if mask!=self.mask:
            self.reset();self.mask=mask
        points=[p for p in (sample.left,sample.right) if p is not None]
        if not points: return None
        coords=tuple(f.update(now,x*self.sensitivity) for f,x in zip(self.filters,(v for p in points for v in p)))
        if self.last is None:
            self.last=(now,coords)
            self.valid_since=now
            return None
        dt=now-self.last[0]
        old=self.last[1]
        self.last=(now,coords)
        velocity=tuple((a-b)/dt for a,b in zip(coords,old))
        magnitude=sum(math.hypot(*velocity[i:i+2]) for i in range(0,len(velocity),2))/len(points)
        if magnitude>12:
            self.reset()
            return None
        sharp=0.
        if self.velocity is not None:
            accel=math.sqrt(sum((a-b)**2 for a,b in zip(velocity,self.velocity))/len(points))/dt
            # Normalize by speed so slow deliberate curves are not treated as accents.
            sharp=clamp((accel-2.)/(22.+8*magnitude))*clamp(magnitude/.5)
        self.velocity=velocity
        def blend(old,new,tau):
            return old+(new-old)*(1-math.exp(-dt/tau))
        self.speed=blend(self.speed,magnitude,.30)
        self.sharpness=blend(self.sharpness,sharp,.55)
        self.activity=blend(self.activity,clamp((magnitude-.08)/1.8),.85)
        spread=clamp((abs(coords[0]-coords[2])-.65)/2.2) if len(points)==2 else None
        height=clamp(.5-sum(coords[1::2])*.5/len(points))
        if now-self.valid_since<self.warmup:
            return None
        # Each optional cue is smoothed independently; missing data is unknown.
        for name in ('reach','extension','palm_turn'):
            value=getattr(sample,name)
            if value is None: self.extra.pop(name,None)
            else: self.extra[name]=blend(self.extra.get(name,value),value,.60)
        self.features=Features(spread,height,self.speed,self.sharpness,self.activity,sample.openness,
            self.extra.get('reach'),self.extra.get('extension'),self.extra.get('palm_turn'))
        return self.features

def targets(features):
    """Movement-to-music hypotheses. Density, dynamics and tension are distinct."""
    f=features
    speed=clamp(f.speed/2.4)
    openness=f.openness
    result={
        "register":f.height,
        "density":clamp(.15+.68*f.activity+.17*(f.spread if f.spread is not None else .5)),
        "flow":clamp(.75-.65*f.sharpness+.12*f.activity),
        "articulation":clamp(.18+.64*f.sharpness+.18*speed),
        "tension":clamp(.30+.46*f.sharpness+.18*speed),
    }
    if f.spread is not None:
        result['energy']=clamp(.12+.48*f.spread+.40*speed)
    if f.reach is not None:
        result['presence']=clamp(f.reach)
    if f.extension is not None and f.spread is not None:
        result['energy']=clamp(result['energy']+.12*(f.extension-.5))
    if f.palm_turn is not None:
        result['articulation']=clamp(result['articulation']+.16*(.5-f.palm_turn))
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
        taus={"energy":.32,"register":.30,"density":.65,"flow":.55,"articulation":.40,"tension":.95,"presence":.75}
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


class IndependentExpressionReader:
    """Track each arm independently. A missing arm never invents a measurement
    or resets the other arm. Only continuous expression uses this reader."""
    def __init__(self,sensitivity=1.):
        self.readers=[ExpressionReader(sensitivity,warmup=.12) for _ in range(2)]
        self.sensitivity=sensitivity
        self.reset()

    def reset(self):
        for r in self.readers:r.reset()
        self.spread=None
        self.last=None

    def update(self,now,sample,excluded=False):
        if excluded:
            self.reset()
            return None
        if sample is None:
            for r in self.readers:
                if r.last is not None and now-r.last[0]>.22:r.reset()
            return None
        feats=[]
        for r,p in zip(self.readers,(sample.left,sample.right)):
            if p is None:
                if r.last is not None and now-r.last[0]>.22:r.reset()
                continue
            f=r.update(now,Sample(p,None,sample.openness,sample.reach,sample.extension,sample.palm_turn))
            if f is not None:feats.append(f)
        if not feats:return None
        def avg(name):return sum(getattr(f,name) for f in feats)/len(feats)
        if len(feats)==2 and sample.left is not None and sample.right is not None:
            target=clamp((abs(sample.left[0]-sample.right[0])*self.sensitivity-.65)/2.2)
            dt=.03 if self.last is None else max(0.,min(.25,now-self.last))
            self.spread=target if self.spread is None else self.spread+(target-self.spread)*(1-math.exp(-dt/.30))
            spread=self.spread
        else:
            self.spread=None
            spread=None
        self.last=now
        return Features(spread,avg('height'),avg('speed'),avg('sharpness'),avg('activity'),
            sample.openness,sample.reach,sample.extension,sample.palm_turn)

class ExpressiveIntentFollower(IntentFollower):
    """Single-arm dynamics use movement speed/activity rather than fictitious spread."""
    def update(self,now,intent,features):
        prior=self.last
        v=super().update(now,intent,features)
        if features is None or features.spread is not None:return v
        dt=.033 if prior is None else min(.15,max(0.,now-prior))
        target=clamp(.20+.55*clamp(features.speed/2.4)+.25*features.activity)
        return replace(v,energy=intent.energy+(target-intent.energy)*(1-math.exp(-dt/.42)))
