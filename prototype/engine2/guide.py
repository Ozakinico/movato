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
    label(('L: クリック ON' if metronome else 'L: クリック OFF') if ja else ('L: click ON' if metronome else 'L: click OFF'),w-156,197,.39,mint if metronome else muted)
    if debug:
        for i,line in enumerate(details):text(line,15,183+i*19,.40,muted)
    return np.vstack((image,ui))


def performance_panel(cv,image,controller,planner,now,held,*,tracked,usable,arms,model_status,model_ready,
                      trial=None,debug=False,details=(),guided=False,manual=False,japanese_font=None,performer_state=None,performer_mode=False,calibration_prompt=None,calibration_status=None,calibrated_axes=(),output_feedback=None,metronome=False,pulse_status=None,pulse_follow=False,preview_width=None):
    """Performer-facing HUD. Show measured control state, not invented feedback.
    Debug overlay remains available independently. No camera-image persistence."""
    import numpy as np
    h,w=image.shape[:2]
    # Capture/inference resolution and performer preview are independent.
    factor=min(1.,960/w,540/h) if preview_width is None else min(preview_width/w,.75*preview_width/h)
    if abs(factor-1.)>1e-6:
        image=cv.resize(image,(max(1,round(w*factor)),max(1,round(h*factor))),interpolation=cv.INTER_LINEAR if factor>1 else cv.INTER_AREA)
    # A minimum layout width keeps labels legible even on a portrait input.
    w=max(640,preview_width or 0,image.shape[1])
    if image.shape[1]<w:
        pad=np.full((image.shape[0],w,3),(20,22,25),dtype=np.uint8)
        x=(w-image.shape[1])//2;pad[:,x:x+image.shape[1]]=image;image=pad
    extra=22 if pulse_status is not None else 0
    height=208+extra+(len(details)*19 if debug else 0)
    ui=np.full((height,w,3),(24,25,28),dtype=np.uint8)
    white=(238,240,242);muted=(165,173,184);mint=(120,222,169);warn=(105,184,250);dim=(64,69,78)
    ja=japanese_font is not None
    def label(s,x,y,scale=.46,color=white,thick=1):
        if ja:
            from ui_text import unicode_label
            unicode_label(ui,s,x,y,scale,color,japanese_font)
            return
        # Fit all text to the available line width; never overlap a neighboring label.
        while cv.getTextSize(s,cv.FONT_HERSHEY_SIMPLEX,scale,thick)[0][0]>w-x-12 and scale>.32:scale-=.025
        cv.putText(ui,s,(x,y),cv.FONT_HERSHEY_SIMPLEX,scale,color,thick,cv.LINE_AA)
    state='FERMATA' if held else controller.state
    phrase=planner.active_at(now)
    if phrase is not None and not phrase.origin<=now<phrase.origin+phrase.seconds:phrase=None
    source=phrase.source.upper() if phrase else 'WAITING'
    label('MOVATO',18,27,.63,white,2)
    states={'STANDBY':'待機','ARMED':'準備','COUNT_IN':'カウント','SCHEDULED':'開始直前','PERFORMING':'演奏中','FERMATA':'一時停止','ENDING':'終了準備','RELEASING':'余韻'}
    # The control intent can already refer to a queued next bar.
    audible_bpm=phrase.intent.bpm if pulse_follow and phrase else controller.intent.bpm
    label(f'{audible_bpm} BPM   /   {states.get(state,state) if ja else state}',154,27,.56,white)
    sources={'MODEL':'AI生成','BRIDGE':'つなぎ','FALLBACK':'導入・代替','WAITING':'再生待ち'}
    if not calibration_prompt:label(f'{sources.get(source,source) if ja else source}   |   AI {planner.model_phrases}',18,49,.44,mint if source=='MODEL' else muted)
    beat,phase=beat_indicator(phrase,now)
    for i in range(4):
        x=w-136+i*31
        cv.circle(ui,(x,24),8,mint if beat==i and not held else dim,-1,cv.LINE_AA)
    if state=='STANDBY':
        message=('Model failed - check terminal output' if 'FAILED' in model_status.upper() else
                 'Model loading - wait before starting' if not model_ready else
                 'Step into frame. Press Enter to start' if guided or manual else
                 'Press Enter or raise both hands to start')
    elif state=='PERFORMING':
        message=trial[1] if trial else 'Move freely to shape the music'
    elif held:message='Music held - V to resume'
    elif state in ('ARMED','COUNT_IN'):message='Count in with four right-hand beats'
    elif state=='SCHEDULED':message='Ready - music starts on the next beat'
    elif state=='ENDING':message='Prepare ending - E cancels'
    else:message='Let the sound decay'
    if ja:
        if state=='STANDBY':
            message=('モデルの読み込みに失敗：ターミナルを確認' if 'FAILED' in model_status.upper() else
                     'AIモデルを読み込み中' if not model_ready else
                     '両肩と両手が画面に入る位置で Enter を押す' if guided or manual else 'Enter または両手を上げて開始')
        elif held:message='一時停止中：V で再開'
        elif state=='PERFORMING':message=trial[1] if trial else '自由に体を動かして音楽を表現する'
        elif state in ('ARMED','COUNT_IN'):message='右手で4拍カウントする'
        elif state=='SCHEDULED':message='まもなく演奏が始まります'
        elif state=='ENDING':message='終了準備中：E で取り消す'
        else:message='余韻が消えるまで待つ'
    if calibration_prompt:
        message=calibration_prompt[0]+'  '+calibration_prompt[1]
    elif state=='STANDBY' and performer_mode and model_ready:
        if calibration_status=='insufficient':message='調整できませんでした：K で再試行、Enter で演奏' if ja else 'Calibration incomplete: K retry / Enter play'
        elif calibrated_axes:message='動作範囲を調整済み：Enter で開始' if ja else 'Movement range calibrated: Enter start'
        else:message='Enter で演奏 / K で動作範囲を調整' if ja else 'Enter play / K personalize movement range'
    label(message,18,76,.62,white,2)
    tracking=('KEYBOARD' if arms is None else 'EXPRESSION ACTIVE' if usable else
              'TRACKING / WARMING UP' if tracked else 'SHOW SHOULDERS AND HANDS')
    if ja:tracking='キーボード操作' if arms is None else '身体操作を反映中' if usable else '認識中：少し待つ' if tracked else '両肩と手を画面内に戻す'
    if performer_mode and performer_state is not None:tracking='演奏表現を操作中' if ja else 'LIVE EXPRESSION INPUT'
    label(tracking,18,99,.44,mint if usable else warn)
    if arms is not None:
        label(f'認識した腕：{arms}/2' if ja else f'{arms}/2 arms   |   {model_status}',w//2,99,.42,muted)
    if trial:label(f'進捗 {trial[0]}' if ja else f'Trial {trial[0]}',w-118,49,.42,muted)
    if calibration_prompt:label('動作範囲の調整中 / K 中止' if ja else 'CALIBRATION / K cancel',18,49,.44,mint)
    axes=(('DYNAMICS',controller.intent.energy),('REGISTER',controller.intent.register),
          ('DENSITY',controller.intent.density),('ARTICULATION',controller.intent.articulation))
    if performer_state is not None:
        axes=(('DYNAMICS',performer_state.energy),('FOCUS',performer_state.register),('DENSITY',performer_state.density),('ARTICULATION',performer_state.articulation))
    if ja:axes=tuple((name,v) for name,(_,v) in zip(('強弱','高低の比重' if performer_mode else '音域','伴奏の比重' if performer_mode else '密度','奏法'),axes))
    cell=(w-36)//4
    for i,(name,value) in enumerate(axes):
        x=18+i*cell
        label(name,x,128,.39,muted)
        cv.rectangle(ui,(x,137),(x+cell-13,144),dim,-1)
        width=round((cell-13)*max(0.,min(1.,value)))
        if width:cv.rectangle(ui,(x,137),(x+width,144),mint if usable else muted,-1)
    if performer_mode and state=='PERFORMING' and output_feedback is not None:
        active,cc,accent=output_feedback
        value='–' if cc is None else str(cc)
        message=(f'発音中 {active} 音 / 強弱出力 {value} / アクセント {round(accent*100)}%' if ja
                 else f'Active notes {active} / Expression {value} / Accent {round(accent*100)}%')
        label(message,18,162,.42,mint if active else muted)
    if ja:
        label('Enter 開始 / Q 中断 / Z 詳細' if guided else 'Enter 開始 / V 一時停止 / E 終了準備 / X 終了 / Q 終了 / Z 詳細',18,179,.43,muted)
        label('K：調整（任意） / Q：終了' if performer_mode and state=='STANDBY' else '指示に合わせて動く・終了まで続ける（途中終了は Q）' if guided else 'キーボード操作' if manual else 'ジェスチャーとキーボードで操作',18,197,.39,muted)
    else:
        label('Enter start   /   Q quit   /   Z details' if guided else
              'Enter start   /   V hold   /   E ending   /   X release   /   Q quit   /   Z details',18,179,.43,muted)
        label('K optional calibration / Q quit' if performer_mode and state=='STANDBY' else 'Fixed trial: transport gestures disabled' if guided else 'Keyboard transport' if manual else 'Gesture and keyboard transport',18,197,.39,muted)
    if pulse_status is not None:
        bpm=pulse_status.get('estimated_bpm')
        if pulse_follow:
            target=pulse_status.get('target_bpm')
            detected=f'{target:.0f}' if target is not None else ('測定中' if ja else 'measuring')
            msg=(f'右手を上下に振る / 演奏 {audible_bpm} → 目標 {detected} BPM' if ja else
                 f'Tap down with right hand / Playing {audible_bpm} → Target {detected} BPM')
            label(msg,18,219,.44,mint if target is not None else muted)
        elif ja:
            msg=('指揮追従' if pulse_follow else '打点同期')+' / '+(f'検出 {bpm:.0f} BPM' if bpm is not None else '右手で一定の拍を刻む')
        else:msg=('Tempo follow' if pulse_follow else 'Stroke sync')+' / '+(f'{bpm:.0f} BPM detected' if bpm is not None else 'Keep a steady right-hand beat')
        if not pulse_follow:label(msg,18,219,.44,mint if bpm is not None else muted)
    if debug:
        for i,line in enumerate(details):label(line,18,218+extra+i*19,.40,muted)
    return np.vstack((image,ui))
