import unittest
from camera import scan,open_camera,choose,Device,open_selected
from camera_names import CameraName,apple_names,ascii_name
from unittest.mock import patch

class Frame:
    shape=(480,640,3)
    size=480*640*3

class Capture:
    def __init__(self,index):
        self.index=index;self.closed=False
    def isOpened(self): return self.index in (0,2,3)
    def set(self,*args): return True
    def read(self): return (True,Frame()) if self.index in (0,3) else (False,None)
    def release(self): self.closed=True

class CV:
    CAP_PROP_FRAME_WIDTH=1
    CAP_PROP_FRAME_HEIGHT=2
    def __init__(self): self.captures=[]
    def VideoCapture(self,index,backend=None):
        c=Capture(index);c.backend=backend;self.captures.append(c);return c

class CameraTests(unittest.TestCase):
    def test_scan_readable_only_and_releases(self):
        cv=CV()
        self.assertEqual([d.index for d in scan(cv,4,metadata=[])],[0,3])
        self.assertTrue(all(c.closed for c in cv.captures))
    def test_open_error_releases(self):
        cv=CV()
        with self.assertRaises(RuntimeError): open_camera(cv,2)
        self.assertTrue(cv.captures[-1].closed)
    def test_selected_capture_kept(self):
        cv=CV()
        cap,frame=open_camera(cv,3)
        self.assertFalse(cap.closed)
        self.assertEqual(frame.shape[1],640)
        cap.release()


class PreviewCV(CV):
    FONT_HERSHEY_SIMPLEX=0
    LINE_AA=0
    WND_PROP_VISIBLE=0
    def __init__(self,keys):
        super().__init__()
        self.keys=iter(keys)
    def flip(self,frame,*args): return frame
    def rectangle(self,*args): pass
    def putText(self,*args): pass
    def imshow(self,*args): pass
    def destroyWindow(self,*args): pass
    def getWindowProperty(self,*args): return 1
    def waitKey(self,*args): return next(self.keys)

class PreviewTests(unittest.TestCase):
    def test_switch_and_confirm(self):
        cv=PreviewCV([ord('n'),13])
        device,cap=choose(cv,[Device(0,640,480,'Built-in'),Device(3,640,480,'USB camera',1200)])
        self.assertEqual(device.index,3)
        self.assertEqual(device.name,'USB camera')
        self.assertEqual(cap.backend,1200)
        self.assertTrue(cv.captures[0].closed)
        self.assertFalse(cap.closed)
        cap.release()
    def test_cancel_releases(self):
        cv=PreviewCV([27])
        self.assertIsNone(choose(cv,[Device(0,640,480)]))
        self.assertTrue(cv.captures[0].closed)


class NameTests(unittest.TestCase):
    def test_metadata_backend_is_used(self):
        cv=CV()
        devices=scan(cv,4,metadata=[CameraName(3,"External",1200)])
        self.assertEqual(devices[0].name,"External")
        self.assertEqual(cv.captures[0].backend,1200)
    def test_fallback_does_not_mislabel(self):
        cv=CV()
        devices=scan(cv,4,metadata=[CameraName(2,"Failed",1200)])
        self.assertEqual([d.name for d in devices],["",""])
        self.assertTrue(all(c.closed for c in cv.captures))
    def test_direct_selection_matches_backend(self):
        cv=CV()
        with patch("camera.names",return_value=[CameraName(3,"USB",1200)]):
            device,cap=open_selected(cv,3)
        self.assertEqual(device.name,"USB")
        self.assertEqual(cap.backend,1200)
        cap.release()
    def test_apple_sort_includes_muxed(self):
        class Native:
            def __init__(self,uid,name): self.uid=uid;self.name=name
            def uniqueID(self): return self.uid
            def localizedName(self): return self.name
        class CaptureDevice:
            @staticmethod
            def devicesWithMediaType_(kind):
                return [Native("z","Built-in"),Native("a","USB")] if kind=="video" else [Native("m","Muxed")]
        class AV:
            AVCaptureDevice=CaptureDevice
            AVMediaTypeVideo="video"
            AVMediaTypeMuxed="muxed"
        self.assertEqual([n.name for n in apple_names(AV,1200)],["USB","Muxed","Built-in"])
    def test_unicode_is_not_mangled_in_metadata(self):
        d=Device(0,640,480,"外部カメラ")
        self.assertIn("外部カメラ",d.label)
        self.assertTrue(ascii_name(d.name).isascii())
