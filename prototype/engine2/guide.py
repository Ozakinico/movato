"""Camera overlay and dedicated status panel; coordinates are guidance, not hit gates."""
from rhythm import beat_indicator

from startup import body_geometry,guide_radius,READY_X,READY_Y,UP,DOWN,in_ready

def draw_targets(cv,image,lm,state,hits=(),role='drums',drums='auto',count_raised=False):
    import math
    h,w=image.shape[:2]
    geometry=body_geometry(lm,w,h)
    if geometry is None or state in ('ENDING','RELEASING'):return
    scale,project,signs=geometry
    radius=guide_radius(scale,w,h)
    starting=state in ('STANDBY','ARMED','COUNT_IN','SCHEDULED')
    for hand,index in (('right',16),('left',15)):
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
        if starting and hand=='right' and state in ('ARMED','COUNT_IN'):
            # The two horizontal marks match the actual crossing thresholds.
            for height,label in ((UP,'LIFT'),(DOWN,'TAP')):
                p1=project(sign*READY_X-.30,height)
                p2=project(sign*READY_X+.30,height)
                cv.line(image,p1,p2,color,2,cv.LINE_AA)
                cv.putText(image,label,(max(3,p2[0]-42),max(14,p2[1]+15)),cv.FONT_HERSHEY_SIMPLEX,.40,color,1,cv.LINE_AA)
            a=project(sign*READY_X,UP)
            b=project(sign*READY_X,DOWN)
            if not count_raised:a,b=b,a
            cv.arrowedLine(image,a,b,color,2,cv.LINE_AA,tipLength=.35)
        elif not starting:
            cv.arrowedLine(image,(x,y),project(sign*READY_X,.82),color,2,cv.LINE_AA,tipLength=.3)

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
        'ARMED':'Move right hand between LIFT and TAP lines. Left hand can relax.',
        'COUNT_IN':f'Count in: {len(controller.taps)}/4. Lift and lower gently; no exact rhythm needed.',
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
    elif state in ('STANDBY','ARMED','COUNT_IN'):
        text('A ready / Space tap also available. R reset.',15,111,.45,muted)
    else:
        text(status[:110],15,111,.45,muted)
    text('T tempo mode (standby)   Y drums (standby)   C role   K calibrate',15,140,.42,muted)
    text('V hold   E ending   X release   R reset   Q quit   Z details',15,161,.42,muted)
    if debug:
        for i,line in enumerate(details):text(line,15,183+i*19,.40,muted)
    return np.vstack((image,ui))
