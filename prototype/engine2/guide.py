"""Camera overlay and dedicated status panel; coordinates are guidance, not hit gates."""
from rhythm import beat_indicator

def draw_targets(cv,image,lm,state,hits=(),role='drums',drums='auto'):
    if not lm or len(lm)<17: return
    import math
    if any(lm[i].visibility<.65 or not math.isfinite(lm[i].x) or not math.isfinite(lm[i].y) for i in (11,12)):return
    h,w=image.shape[:2]
    xy=lambda i:(int((1-lm[i].x)*w),int(lm[i].y*h))
    r,l=xy(12),xy(11)
    scale=max(24,abs(r[0]-l[0]))
    radius=max(18,min(52,int(scale*.23)))
    armed=state in ('STANDBY','ARMED','COUNT_IN','SCHEDULED')
    if state in ('ENDING','RELEASING'):return
    for hand,shoulder,other,index in (('right',r,l,16),('left',l,r,15)):
        direction=1 if shoulder[0]>=other[0] else -1
        x=max(radius+3,min(w-radius-3,int(shoulder[0]+direction*.16*scale)))
        y=max(radius+24,min(h-radius-3,int(shoulder[1]+(-.42 if armed else .48)*scale)))
        visible=lm[index].visibility>=.65 and math.isfinite(lm[index].x) and math.isfinite(lm[index].y)
        wrist=xy(index) if visible else None
        inside=visible and ((wrist[0]-x)**2+(wrist[1]-y)**2)<=radius**2
        color=(95,220,120) if inside or hand in hits else (160,215,250) if hand=='right' else (245,175,120)
        cv.circle(image,(x,y),radius,color,2,cv.LINE_AA)
        label=('READY' if state=='STANDBY' else 'COUNT' if hand=='right' else 'HOLD') if armed else (
            'MELODY' if hand=='right' and role=='melody' else 'BEAT' if hand=='right' and role=='conduct' else
            'DRUM OFF' if drums=='off' else 'KICK' if hand=='right' else 'SNARE')
        cv.putText(image,label,(max(3,x-radius),max(14,y-radius-8)),cv.FONT_HERSHEY_SIMPLEX,.52,color,2,cv.LINE_AA)
        if (armed and state!='STANDBY' and hand=='right') or not armed:
            end=(x,min(h-5,y+int(.34*scale)))
            cv.arrowedLine(image,(x,y),end,color,2,cv.LINE_AA,tipLength=.3)

def panel(cv,image,controller,planner,now,held,drums,last_hit,status,debug=False,details=(),role='drums',rearm=False):
    import numpy as np
    h,w=image.shape[:2]
    factor=min(1.,960/w,540/h)
    if factor<1: image=cv.resize(image,(round(w*factor),round(h*factor)),interpolation=cv.INTER_AREA)
    w=image.shape[1]
    height=180+(len(details)*19 if debug else 0)
    ui=np.full((height,w,3),(24,25,28),dtype=np.uint8)
    white=(238,240,242);muted=(162,169,181);accent=(115,224,163)
    def text(s,x,y,size=.49,color=white,thick=1):
        cv.putText(ui,s,(x,y),cv.FONT_HERSHEY_SIMPLEX,size,color,thick,cv.LINE_AA)
    state='FERMATA' if held else controller.state
    v=controller.intent
    text(f"{round(v.bpm)} BPM",15,35,1.,white,2)
    text(f"{'FOLLOW' if controller.tempo_dynamic else 'LOCKED'}  /  DRUMS {drums.upper()}",15,57,.44,muted)
    text(state,max(15,w-205),30,.65,accent,2)
    phrase=planner.active_at(now)
    beat,phase=beat_indicator(phrase,now)
    if state in ('ARMED','COUNT_IN','SCHEDULED'):
        beat=None
    for i in range(4):
        x=max(160,w//2-68)+i*32
        active=(beat==i and not held) or (state in ('ARMED','COUNT_IN','SCHEDULED') and i<len(controller.taps))
        cv.circle(ui,(x,31),10,accent if active else (70,75,85),-1 if active else 2,cv.LINE_AA)
    message={
        'STANDBY':'Raise both hands into the ready circles.',
        'ARMED':'Tap downward 4 times with your right hand. Keep the left ready.',
        'COUNT_IN':f'Count in: {len(controller.taps)}/4. Keep tapping at a comfortable pace.',
        'SCHEDULED':'Tempo set. Music starts on the next beat.',
        'PERFORMING':'Right = kick  /  Left = snare. Follow the beat lights.',
        'ENDING':'Close both hands to finish. Open outward to cancel.',
        'RELEASING':'Let the sound decay, then lower your hands.',
        'FERMATA':'Music held. Press V to continue.'
    }.get(state,state)
    if state=='STANDBY' and rearm: message='Lower both hands before preparing again.'
    if state=='PERFORMING' and role=='conduct':
        message='Right hand = conducting. Left hand = snare.'
    if state=='PERFORMING' and role=='melody':
        message='Right hand = melody. Left hand = snare.'
    if state=='PERFORMING' and drums=='off' and role=='drums': message='Drums are off. Move freely to shape the music.'
    text(message,15,87,.48)
    if beat is not None and not held:
        x=max(160,w//2-68); cv.line(ui,(x-10,49),(x+106,49),(67,73,82),2,cv.LINE_AA)
        cv.line(ui,(x-10,49),(x-10+int(116*phase),49),accent,2,cv.LINE_AA)
    if last_hit and now-last_hit[0]<1.1:
        _,kind,target=last_hit
        text(f"{kind.upper()}  |  {'queued' if target>now else 'scheduled time passed'}  |  beat synced",15,111,.47,accent)
    else:
        text(status[:110],15,111,.45,muted)
    text('T tempo mode (standby)   Y drums (standby)   C role   K calibrate',15,140,.42,muted)
    text('V hold   E ending   X release   R reset   Q quit   Z details',15,161,.42,muted)
    if debug:
        for i,line in enumerate(details):text(line,15,183+i*19,.40,muted)
    return np.vstack((image,ui))
