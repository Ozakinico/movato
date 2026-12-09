"""Startup-only camera metadata. Match the capture backend, never guess names.
macOS enumeration mirrors the pinned OpenCV 4.11 AVFoundation source."""
from dataclasses import dataclass
import platform
import warnings

@dataclass(frozen=True)
class CameraName:
    index: int
    name: str
    backend: int

def apple_names(av,backend):
    video=av.AVCaptureDevice.devicesWithMediaType_(av.AVMediaTypeVideo)
    muxed=av.AVCaptureDevice.devicesWithMediaType_(av.AVMediaTypeMuxed)
    devices=sorted([*video,*muxed],key=lambda d:str(d.uniqueID()))
    return [CameraName(i,str(d.localizedName()),backend) for i,d in enumerate(devices)]

def names(cv):
    try:
        system=platform.system()
        if system=="Darwin":
            import AVFoundation as av
            return apple_names(av,cv.CAP_AVFOUNDATION)
        if system in ("Windows","Linux"):
            from cv2_enumerate_cameras import enumerate_cameras
            backend=cv.CAP_MSMF if system=="Windows" else cv.CAP_V4L2
            return [CameraName(x.index,str(x.name),x.backend) for x in enumerate_cameras(backend)]
    except Exception as exc:
        warnings.warn(f"Camera names unavailable: {exc}; using numeric camera selection",RuntimeWarning)
    return []

def backend_name(cv,backend):
    if backend is None: return "AUTO"
    try: return cv.videoio_registry.getBackendName(backend)
    except Exception: return str(backend)

def ascii_name(name):
    # OpenCV Hershey fonts cannot display Unicode. The full original name
    # is also printed to the terminal and used for the native window title.
    return name if name.isascii() else "See window title / terminal for device name"

def title(cv,window,label):
    try: cv.setWindowTitle(window,label)
    except Exception: pass
