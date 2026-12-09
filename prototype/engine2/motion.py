"""Detailed hand landmarks, aspect-correct geometry, conservative cutoff recognition."""
from dataclasses import dataclass
from itertools import permutations
import math

def distance(a,b):
    return math.hypot(a[0]-b[0],a[1]-b[1])

def clamp(x):
    return max(0.,min(1.,x))

@dataclass(frozen=True)
class Hand:
    wrist: tuple
    index: tuple
    openness: float
    pinch: float
    palm_turn: float|None=None

def describe(points,aspect=1.,depths=None):
    if len(points)!=21:
        return None
    p=[(x*aspect,y) for x,y in points]
    if not all(math.isfinite(v) for q in p for v in q):
        return None
    palm=distance(p[0],p[9])
    if palm<.018:
        return None
    extensions=[]
    for m,j,k,t in ((5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)):
        chain=distance(p[m],p[j])+distance(p[j],p[k])+distance(p[k],p[t])
        if chain<.008:
            return None
        extensions.append(clamp((distance(p[m],p[t])/chain-.45)/.48))
    turn=None
    if depths is not None and len(depths)==21 and all(math.isfinite(z) for z in depths):
        # Relative palm normal, not absolute orientation or a handedness label.
        a=(p[5][0]-p[0][0],p[5][1]-p[0][1],(depths[5]-depths[0])*aspect)
        b=(p[17][0]-p[0][0],p[17][1]-p[0][1],(depths[17]-depths[0])*aspect)
        cross=(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
        size=math.sqrt(sum(v*v for v in cross))
        if size>palm*palm*.08:
            turn=clamp(abs(cross[2])/size)
    return Hand(p[0],p[8],sum(extensions)/4,clamp(1-distance(p[4],p[8])/palm),turn)

def associate(wrists,hands,scale):
    if scale<=0:
        return {}
    hands=[h for h in hands if h is not None]
    names=list(wrists)
    options=[]
    for k in range(1,min(len(names),len(hands))+1):
        for ns in permutations(names,k):
            for hs in permutations(range(len(hands)),k):
                pairs=list(zip(ns,hs))
                ds=[distance(wrists[n],hands[i].wrist)/scale for n,i in pairs]
                if max(ds)<=.65:
                    options.append((sum(ds)+.85*(len(names)-k),dict(pairs)))
    if not options:
        return {}
    options.sort(key=lambda x:x[0])
    best=options[0][1]
    rival=next((x for x in options if x[1]!=best),None)
    if rival and rival[0]-options[0][0]<.12:
        return {n:hands[i] for n,i in best.items() if rival[1].get(n)==i}
    return {n:hands[i] for n,i in best.items()}

class Euro:
    def __init__(self):
        self.reset()
    def reset(self):
        self.t=self.raw=self.value=None
        self.derivative=0.
    def update(self,t,x):
        if self.t is None or not 0<t-self.t<=.25:
            self.t,self.raw,self.value=t,x,x
            self.derivative=0.
            return x
        dt=t-self.t
        def alpha(c): return 1/(1+1/(2*math.pi*c*dt))
        self.derivative+=alpha(1.)*((x-self.raw)/dt-self.derivative)
        self.value+=alpha(1.5+2*abs(self.derivative))*(x-self.value)
        self.t,self.raw=t,x
        return self.value

class EndingGesture:
    """Open hands, gather inward, then close both. No timeout or lost tracking
    may emit cutoff. Preparation is reversible; final release is explicit."""
    def __init__(self):
        self.reset()
    def reset(self):
        self.last=None
        self.open_since=None
        self.anchor=None
        self.armed=False
        self.prepared=None
        self.closed_since=None
    def update(self,now,valid,spread,left,right,level=True):
        if not valid or not level or (self.last is not None and now-self.last>.20):
            was=self.prepared is not None
            self.reset()
            if was:
                return ("cancel",)
            if not valid or not level:
                return ()
        self.last=now
        both_open=min(left,right)>.72
        both_closed=max(left,right)<.32
        if self.prepared is None:
            if both_open and spread>=.85:
                if self.open_since is None:
                    self.open_since=now
                    self.anchor=spread
                self.anchor=max(self.anchor,spread)
                if now-self.open_since>=.25:
                    self.armed=True
            elif not self.armed:
                self.open_since=self.anchor=None
                return ()
            if self.open_since is None:
                return ()
            if now-self.open_since>2.:
                self.reset()
                return ()
            if self.armed and spread<=self.anchor-.30:
                self.prepared=now
                self.closed_since=now if both_closed else None
                return ("prepare",)
            return ()
        if now-self.prepared>3.5 or (both_open and spread>=self.anchor-.10):
            self.reset()
            return ("cancel",)
        if both_closed:
            if self.closed_since is None:
                self.closed_since=now
            if now-self.closed_since>=.065:
                self.reset()
                return ("cutoff",)
        else:
            self.closed_since=None
        return ()

class MotionTracker:
    """Reuse the pinned MediaPipe runtime. Tasks migration remains a benchmark."""
    def __init__(self,mp,quality="full",hands=True):
        self.mp=mp
        self.pose=mp.solutions.pose.Pose(model_complexity={"lite":0,"full":1,"heavy":2}[quality],
            min_detection_confidence=.6,min_tracking_confidence=.6)
        self.hands=None
        try:
            if hands:
                self.hands=mp.solutions.hands.Hands(static_image_mode=False,max_num_hands=2,
                    model_complexity=0 if quality=="lite" else 1,
                    min_detection_confidence=.6,min_tracking_confidence=.65)
        except BaseException:
            self.pose.close()
            raise
        self.filters={n:Euro() for n in ("left","right")}
    def process(self,rgb,now):
        import time
        t=time.perf_counter()
        pose=self.pose.process(rgb)
        pose_ms=(time.perf_counter()-t)*1000
        t=time.perf_counter()
        hr=self.hands.process(rgb) if self.hands is not None else None
        hand_ms=(time.perf_counter()-t)*1000
        lm=pose.pose_landmarks.landmark if pose.pose_landmarks else None
        aspect=rgb.shape[1]/rgb.shape[0]
        matched={}
        if lm and all(lm[i].visibility>=.65 for i in (11,12)):
            scale=distance((lm[11].x*aspect,lm[11].y),(lm[12].x*aspect,lm[12].y))
            wrists={n:(lm[i].x*aspect,lm[i].y) for n,i in (("left",15),("right",16)) if lm[i].visibility>=.65}
            detected=[describe([(p.x,p.y) for p in h.landmark],aspect,[p.z for p in h.landmark]) for h in (hr.multi_hand_landmarks or [])] if hr else []
            matched=associate(wrists,detected,scale)
        filtered={}
        for name,f in self.filters.items():
            if name in matched:
                h=matched[name]
                filtered[name]=Hand(h.wrist,h.index,f.update(now,h.openness),h.pinch,h.palm_turn)
            else:
                f.reset()
        return pose,hr,filtered,pose_ms,hand_ms
    def draw(self,image,pose,hr):
        if pose.pose_landmarks:
            self.mp.solutions.drawing_utils.draw_landmarks(image,pose.pose_landmarks,self.mp.solutions.pose.POSE_CONNECTIONS)
        if hr:
            for hand in hr.multi_hand_landmarks or []:
                self.mp.solutions.drawing_utils.draw_landmarks(image,hand,self.mp.solutions.hands.HAND_CONNECTIONS)
    def close(self):
        self.pose.close()
        if self.hands is not None:
            self.hands.close()

class PinchGate:
    """Opt-in direct melody gate. Hysteresis prevents one-frame role changes."""
    def __init__(self):
        self.reset()
    def reset(self):
        self.since=None
        self.last=None
        self.active=False
    def update(self,now,value):
        if value is None or (self.last is not None and now-self.last>.25):
            self.reset()
            if value is None: return False
        self.last=now
        if self.active:
            if value<.52:
                self.reset()
            return self.active
        if value>.72:
            if self.since is None: self.since=now
            if now-self.since>=.15: self.active=True
        else:
            self.since=None
        return self.active
