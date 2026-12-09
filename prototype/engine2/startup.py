"""Shared body-relative startup guide and gentle count detector.
Count relative oscillations, not crossings of a fixed screen height.
No camera frames or personal measurements are persisted.
"""
import math

READY_X=.66
READY_Y=-.32
READY_RADIUS=.43
# Relative excursion in shoulder widths. No mandatory absolute tap height.
DOWN_DISTANCE=.085
UP_DISTANCE=.065

def in_ready(point):
    if point is None: return False
    x,y=point
    return math.hypot(abs(x)-READY_X,y-READY_Y)<=READY_RADIUS

def ready_pose(sample):
    return sample is not None and in_ready(sample.left) and in_ready(sample.right)

def count_point(lm,aspect,sample,hands):
    """Blend the detailed hand index with its wrist so small wrist rotations
    are usable. Source changes must never be interpreted as movement."""
    if sample is None or sample.right is None: return None,None
    hand=hands.get('right')
    if hand is None: return sample.right,'wrist'
    a=(lm[11].x*aspect,lm[11].y);b=(lm[12].x*aspect,lm[12].y)
    scale=math.dist(a,b)
    if scale<.08:return sample.right,'wrist'
    cx,cy=(a[0]+b[0])/2,(a[1]+b[1])/2
    ux,uy=(b[0]-a[0])/scale,(b[1]-a[1])/scale
    if ux<0:ux,uy=-ux,-uy
    x=(hand.wrist[0]+hand.index[0])/2-cx
    y=(hand.wrist[1]+hand.index[1])/2-cy
    p=((x*ux+y*uy)/scale,(-x*uy+y*ux)/scale)
    if not all(math.isfinite(v) and abs(v)<5 for v in p):return sample.right,'wrist'
    return p,'hand'

class CountStroke:
    """Hysteretic relative movement, independent of hand height and speed.
    Each down excursion requires a fresh upward excursion before another count.
    The first down may follow the deliberate ready pose. A source switch or gap
    re-baselines without emitting a count, preserving Controller progress."""
    def __init__(self,sensitivity=1.):
        self.sensitivity=sensitivity
        self.reset()

    def reset(self):
        self.raised=True
        self.last=None
        self.last_hit=-1e9
        self.extreme=None
        self.point=None
        self.source=None
        self.progress=0.
        self.reason="Show your right hand"

    @property
    def threshold(self):
        return (DOWN_DISTANCE if self.raised else UP_DISTANCE)/self.sensitivity

    def update(self,now,point,source='wrist'):
        if point is None or not all(math.isfinite(x) for x in point):
            self.last=None
            self.point=None
            self.progress=0.
            self.reason="Hand not tracked; count kept"
            return False
        y=point[1]
        if self.last is None or source!=self.source or not 0<now-self.last<=.65:
            self.last=now
            self.source=source
            self.point=point
            self.extreme=y
            self.progress=0.
            self.reason="Move down" if self.raised else "Lift slightly"
            return False
        dt=now-self.last
        old=self.point
        self.last=now
        self.point=point
        # Do not interpret landmark jumps as intentional strikes.
        if math.dist(old,point)>max(.24,5*dt):
            self.extreme=y
            self.progress=0.
            self.reason="Tracking jump; count kept"
            return False
        if self.raised:
            self.extreme=min(self.extreme,y)
            self.progress=min(1.,(y-self.extreme)/self.threshold)
            self.reason="Move down"
            if y-self.extreme>=self.threshold and now-self.last_hit>=.286:
                self.raised=False
                self.extreme=y
                self.last_hit=now
                self.progress=0.
                self.reason="Count detected; lift slightly"
                return True
        else:
            self.extreme=max(self.extreme,y)
            self.progress=min(1.,(self.extreme-y)/self.threshold)
            self.reason="Lift slightly"
            if self.extreme-y>=self.threshold:
                self.raised=True
                self.extreme=y
                self.progress=0.
                self.reason="Move down"
        return False

def body_geometry(lm,width,height):
    """Mirrored pixel projection of the same shoulder axes as body_sample."""
    if not lm or len(lm)<17: return None
    def valid(i):
        p=lm[i]
        return p.visibility>=.65 and math.isfinite(p.x) and math.isfinite(p.y)
    if not all(valid(i) for i in (11,12)): return None
    a=(lm[11].x*width,lm[11].y*height)
    b=(lm[12].x*width,lm[12].y*height)
    scale=math.dist(a,b)
    if scale<.08*height:return None
    cx,cy=(a[0]+b[0])/2,(a[1]+b[1])/2
    ux,uy=(b[0]-a[0])/scale,(b[1]-a[1])/scale
    if ux<0:ux,uy=-ux,-uy
    vx,vy=-uy,ux
    def project(x,y):
        return (round(width-(cx+scale*(x*ux+y*vx))),round(cy+scale*(x*uy+y*vy)))
    signs={'left':1 if (a[0]-cx)*ux+(a[1]-cy)*uy>=0 else -1}
    signs['right']=-signs['left']
    return scale,project,signs

def guide_radius(scale,width,height):
    # No fixed 52 px ceiling: near and distant bodies have different sizes.
    return max(8,round(min(READY_RADIUS*scale,.22*min(width,height))))
