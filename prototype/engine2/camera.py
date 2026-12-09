"""OpenCV camera enumeration and preview selection with optional OS metadata.
Indices are backend-local, not stable hardware identifiers. No image is saved.
"""
from dataclasses import dataclass,replace
import time
from camera_names import names,backend_name,ascii_name,title

@dataclass(frozen=True)
class Device:
    index: int
    width: int
    height: int
    name: str=""
    backend: int|None=None

    @property
    def label(self):
        return f'Camera {self.index} — {self.name or "Name unavailable"}'

def readable(ok,frame):
    return bool(ok and frame is not None and getattr(frame,"size",0))

def open_camera(cv,index,height=720,backend=None):
    """Try the requested resolution, then native defaults. Startup reads
    may temporarily be empty; each failed capture is released before retry.
    The backend itself can block inside read(), so this is not a hard timeout.
    """
    error=None
    for requested in (height,None):
        cap=cv.VideoCapture(index) if backend is None else cv.VideoCapture(index,backend)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open camera {index}")
            if requested is not None:
                cap.set(cv.CAP_PROP_FRAME_WIDTH,{480:640,720:1280,1080:1920}[requested])
                cap.set(cv.CAP_PROP_FRAME_HEIGHT,requested)
            for attempt in range(8):
                ok,frame=cap.read()
                if readable(ok,frame):
                    return cap,frame
                if attempt<7: time.sleep(.08)
            raise RuntimeError(f"Camera {index} opened but returned no frame")
        except RuntimeError as exc:
            error=exc
            cap.release()
            if requested is not None: time.sleep(.25)
        except BaseException:
            cap.release()
            raise
    raise RuntimeError(f"{error}; check camera permission, connection or other camera apps")

def discover(cv,limit=6):
    """Use metadata without opening all devices. Numeric probing is a fallback."""
    metadata=names(cv)
    if metadata:
        return [Device(m.index,0,0,m.name,m.backend) for m in metadata]
    return scan(cv,limit,metadata=[])

def scan(cv,limit=6,height=480,metadata=None):
    metadata=names(cv) if metadata is None else metadata
    devices=[]
    # Use native indices only with the backend which enumerated them.
    candidates=[(m.index,m.name,m.backend) for m in metadata] or [(i,"",None) for i in range(limit)]
    for index,name,backend in candidates:
        try:
            cap,frame=open_camera(cv,index,height,backend)
        except RuntimeError:
            continue
        try:
            devices.append(Device(index,int(frame.shape[1]),int(frame.shape[0]),name,backend))
        finally:
            cap.release()
    # Some cameras may be available through AUTO but not the enumerated
    # backend. Do not transfer metadata names across incompatible indices.
    if not devices and metadata:
        return scan(cv,limit,height,metadata=[])
    return devices

def open_selected(cv,index,height=720):
    meta=next((x for x in names(cv) if x.index==index),None)
    if meta is not None:
        cap,frame=open_camera(cv,index,height,meta.backend)
        return Device(index,int(frame.shape[1]),int(frame.shape[0]),meta.name,meta.backend),cap
    cap,frame=open_camera(cv,index,height)
    return Device(index,int(frame.shape[1]),int(frame.shape[0])),cap

def choose(cv,devices,height=720,preferred=0):
    """Return selected Device and open capture; Esc cancels. Only one open."""
    if not devices:
        raise RuntimeError("No readable cameras found")
    devices=list(devices)
    indexes=[d.index for d in devices]
    pos=indexes.index(preferred) if preferred in indexes else 0
    cap=None
    failures=0
    error=None
    window="movato / choose camera"
    try:
        while True:
            device=devices[pos]
            if cap is None and error is None:
                try:
                    cap,frame=open_camera(cv,device.index,height,device.backend)
                    device=replace(device,width=int(frame.shape[1]),height=int(frame.shape[0]))
                    devices[pos]=device
                    print(device.label,flush=True)
                    failures=0
                except RuntimeError as exc:
                    error=str(exc)
                    print(error,flush=True)
            elif cap is not None:
                ok,new=cap.read()
                if readable(ok,new):
                    frame=new
                    failures=0
                else:
                    failures+=1
                    if failures>=10:
                        cap.release()
                        cap=None
                        error=f"Camera {device.index} stopped returning frames"
            if error is not None:
                import numpy as np
                image=np.full((360,640,3),28,dtype=np.uint8)
                cv.putText(image,"No camera frame", (18,150),cv.FONT_HERSHEY_SIMPLEX,.8,(230,230,230),2,cv.LINE_AA)
                cv.putText(image,"R retry | N/P another camera | Esc cancel",(18,190),cv.FONT_HERSHEY_SIMPLEX,.55,(230,230,230),1,cv.LINE_AA)
                resolution="unavailable"
            else:
                image=cv.flip(frame,1)
                resolution=f"{frame.shape[1]}x{frame.shape[0]}"
            cv.rectangle(image,(0,0),(image.shape[1],100),(22,22,22),-1)
            cv.putText(image,f"Camera {indexes[pos]} ({pos+1}/{len(indexes)}) {resolution} {backend_name(cv,device.backend)}",
                (8,24),cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv.LINE_AA)
            cv.putText(image,ascii_name(device.name or "Name unavailable"),(8,48),cv.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv.LINE_AA)
            cv.putText(image,"N next | P previous | R retry | Enter select | Esc cancel",
                (8,78),cv.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv.LINE_AA)
            cv.imshow(window,image)
            title(cv,window,device.label)
            key=cv.waitKey(15)&255
            try:
                if cv.getWindowProperty(window,cv.WND_PROP_VISIBLE)<1: return None
            except Exception: pass
            if key in (10,13) and cap is not None and error is None and failures==0:
                selected=cap
                cap=None
                return device,selected
            if key in (27,ord("q")):
                return None
            if key in (ord("n"),ord("p"),ord("r")):
                if cap is not None: cap.release()
                cap=None
                error=None
                failures=0
                if key!=ord("r"):
                    pos=(pos+(1 if key==ord("n") else -1))%len(indexes)
                time.sleep(.25)
    finally:
        if cap is not None: cap.release()
        try: cv.destroyWindow(window)
        except Exception: pass
