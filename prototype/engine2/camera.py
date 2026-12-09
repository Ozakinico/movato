"""OpenCV camera enumeration and preview selection, without new dependencies.
Indices are backend-local, not stable hardware identifiers. No image is saved.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Device:
    index: int
    width: int
    height: int

def open_camera(cv,index,height=720):
    cap=cv.VideoCapture(index)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}; check permission or availability")
        cap.set(cv.CAP_PROP_FRAME_WIDTH,{480:640,720:1280,1080:1920}[height])
        cap.set(cv.CAP_PROP_FRAME_HEIGHT,height)
        ok,frame=cap.read()
        if not ok or frame is None or not getattr(frame,"size",0):
            raise RuntimeError(f"Camera {index} opened but returned no frame")
        return cap,frame
    except BaseException:
        cap.release()
        raise

def scan(cv,limit=6,height=480):
    devices=[]
    for i in range(limit):
        try:
            cap,frame=open_camera(cv,i,height)
        except RuntimeError:
            continue
        try:
            devices.append(Device(i,int(frame.shape[1]),int(frame.shape[0])))
        finally:
            cap.release()
    return devices

def choose(cv,devices,height=720,preferred=0):
    """Return selected open capture and first frame; Esc cancels. Only one open."""
    if not devices:
        raise RuntimeError("No readable cameras found")
    indexes=[d.index for d in devices]
    pos=indexes.index(preferred) if preferred in indexes else 0
    cap=None
    failures=0
    window="movato / choose camera"
    try:
        while True:
            if cap is None:
                cap,frame=open_camera(cv,indexes[pos],height)
                failures=0
            else:
                ok,new=cap.read()
                if ok and new is not None and getattr(new,"size",0):
                    frame=new
                    failures=0
                else:
                    failures+=1
                    if failures>=5:
                        raise RuntimeError(f'Camera {indexes[pos]} stopped returning frames; reconnect and retry')
            image=cv.flip(frame,1)
            cv.rectangle(image,(0,0),(image.shape[1],76),(22,22,22),-1)
            cv.putText(image,f"Camera {indexes[pos]} ({pos+1}/{len(indexes)}) {frame.shape[1]}x{frame.shape[0]}",
                (8,24),cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv.LINE_AA)
            cv.putText(image,"N next | P previous | Enter select | Esc cancel",
                (8,52),cv.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv.LINE_AA)
            cv.imshow(window,image)
            key=cv.waitKey(15)&255
            try:
                if cv.getWindowProperty(window,cv.WND_PROP_VISIBLE)<1: return None
            except Exception: pass
            if key in (10,13) and failures==0:
                selected=cap
                cap=None
                return indexes[pos],selected
            if key in (27,ord("q")):
                return None
            if key in (ord("n"),ord("p")):
                cap.release()
                cap=None
                pos=(pos+(1 if key==ord("n") else -1))%len(indexes)
    finally:
        if cap is not None: cap.release()
        try: cv.destroyWindow(window)
        except Exception: pass
