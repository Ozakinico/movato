"""Camera overlay and dedicated status panel; coordinates are guidance, not hit gates."""
from rhythm import beat_indicator

from startup import body_geometry,guide_radius,READY_X,READY_Y

def draw_targets(cv,image,lm,state,hits=(),role='drums',drums='auto',count=None):
    import math
    h,w=image.shape[:2]
    geometry=body_geometry(lm,w,h)
    if geometry is None or state in ('ENDING','RELEASING'):return
    scale,project,signs=geometry
    radius=guide_radius(scale,w,h)
    starting=state in ('STANDBY','ARMED','COUNT_IN','SCHEDULED')
    for hand,index in (('right',16),('left',15)):
        if state in ('ARMED','COUNT_IN','SCHEDULED'):
            if hand=='left' or state=='SCHEDULED': continue
            if count is None or count.point is None: continue
            x,y=project(*count.point)
            color=(95,220,120) if hand in hits else (160,215,250)
            cv.circle(image,(x,y),max(8,round(radius*.38)),color,2,cv.LINE_AA)
            target_y=count.extreme+(count.threshold if count.raised else -count.threshold)
            tx,ty=project(count.point[0],target_y)
            cv.line(image,(tx-radius,ty),(tx+radius,ty),color,2,cv.LINE_AA)
            cv.arrowedLine(image,(x,y),(tx,ty),color,2,cv.LINE_AA,tipLength=.35)
            cv.putText(image,'TAP' if count.raised else 'LIFT',(max(3,tx-radius),max(14,ty-12)),cv.FONT_HERSHEY_SIMPLEX,.53,color,2,cv.LINE_AA)
            continue
        sign=signs[hand]
        x,y=project(sign*READY_X,READY_Y if starting else .48)
        visible=lm[index].visibility>=.65 and math.isfinite(lm[index].x) and math.isfinite(lm[index].y)
        wrist=(round((1-lm[index].x)*w),round(lm[index].y*h)) if visible else None
        inside=visible and math.dist(wrist,(x,y))<=radius
        color=(95,220,120) if inside or hand in hits else (160,215,250) if hand=='right' else (245,175,120)
        cv.circle(image,(x,y),radius,color,2,cv.LINE_AA)
        if starting:
            label='READY' if state=='STANDBY' else 'UP / DOWN' if hand=='right' else 'RELAX'
        else:
            label=('MELODY' if hand=='right' and role=='melody' else 'BEAT' if hand=='right' and role=='conduct' else
                   'DRUM OFF' if drums=='off' else 'KICK' if hand=='right' else 'SNARE')
        cv.putText(image,label,(max(3,x-radius),max(14,y-radius-8)),cv.FONT_HERSHEY_SIMPLEX,.52,color,2,cv.LINE_AA)
        if not starting:
            cv.arrowedLine(image,(x,y),project(sign*READY_X,.82),color,2,cv.LINE_AA,tipLength=.3)

def panel(cv,image,controller,planner,now,held,drums,last_hit,status,debug=False,details=(),role='drums',rearm=False,count=None,*,guided=False):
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
        'ARMED':'Gently bounce your right hand four times. Any height is OK.',
        'COUNT_IN':f'Count in: {len(controller.taps)}/4. Keep moving at your own pace.',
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
    if guided:
        message='Press Enter when model is ready.' if state=='STANDBY' else 'Move freely: guided trial, fixed tempo.'
    text(message,15,87,.48)
    if beat is not None and not held:
        x=max(160,w//2-68); cv.line(ui,(x-10,49),(x+106,49),(67,73,82),2,cv.LINE_AA)
        cv.line(ui,(x-10,49),(x-10+int(116*phase),49),accent,2,cv.LINE_AA)
    if last_hit and now-last_hit[0]<1.1:
        _,kind,target=last_hit
        text(f"{kind.upper()}  |  {'queued' if target>now else 'scheduled time passed'}  |  beat synced",15,111,.47,accent)
    elif state in ('ARMED','COUNT_IN') and count is not None:
        text(f'{count.reason}  |  {count.source or "-"}',15,111,.47,accent)
        x=max(160,w//2-68)
        cv.line(ui,(x-10,49),(x+106,49),(67,73,82),3,cv.LINE_AA)
        cv.line(ui,(x-10,49),(x-10+round(116*count.progress),49),accent,3,cv.LINE_AA)
    elif state=='STANDBY':
        text(status[:110] if guided else 'Enter: start at preset BPM. Space: tap tempo.',15,111,.45,muted)
    else:
        text(status[:110],15,111,.45,muted)
    text('Guided trial: gesture start / stop / tap tempo disabled' if guided else 'T tempo mode (standby)   Y drums (standby)   C role   K calibrate',15,140,.42,muted)
    text('Enter start   Q quit   Z details' if guided else 'Enter start   Space count   R reset   Q quit' if state in ('STANDBY','ARMED','COUNT_IN') else 'V hold   E ending   X release   R reset   Q quit   Z details',15,161,.42,muted)
    if debug:
        for i,line in enumerate(details):text(line,15,183+i*19,.40,muted)
    return np.vstack((image,ui))
