"""Shared body-relative startup guide and gentle count detector.
The count is a deliberate up/down crossing, not a high-speed percussion hit.
No camera frames or personal measurements are persisted.
"""
import math

READY_X=.66
READY_Y=-.32
READY_RADIUS=.38
UP=-.12
DOWN=.08

def in_ready(point):
    if point is None: return False
    x,y=point
    return math.hypot(abs(x)-READY_X,y-READY_Y)<=READY_RADIUS

def ready_pose(sample):
    return sample is not None and in_ready(sample.left) and in_ready(sample.right)

class CountStroke:
    def __init__(self):
        self.reset()

    def reset(self):
        self.raised=False
        self.last=None
        self.last_hit=-1e9

    def update(self,now,point):
        if point is None or not all(math.isfinite(x) for x in point):
            self.reset()
            return False
        if self.last is not None and not 0<now-self.last<=.40:
            self.raised=False
        self.last=now
        y=point[1]
        if y<=UP:
            self.raised=True
        elif y>=DOWN and self.raised:
            self.raised=False
            if now-self.last_hit>=.20:
                self.last_hit=now
                return True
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
