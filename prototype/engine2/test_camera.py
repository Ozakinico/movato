import unittest
from camera import scan,discover,open_camera,choose,Device,open_selected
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

class NoWait(unittest.TestCase):
    def setUp(self):
        sleeper=patch('camera.time.sleep')
        sleeper.start();self.addCleanup(sleeper.stop)

class CameraTests(NoWait):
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

class PreviewTests(NoWait):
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


class NameTests(NoWait):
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


class DelayedCapture(Capture):
    def __init__(self,index):
        super().__init__(index);self.reads=0
    def read(self):
        self.reads+=1
        return (False,None) if self.reads<4 else super().read()

class StartupTests(NoWait):
    def test_warmup_retries(self):
        cv=CV();cap=DelayedCapture(0)
        with patch.object(cv,'VideoCapture',return_value=cap):
            selected,_=open_camera(cv,0)
        self.assertIs(selected,cap)
        self.assertEqual(cap.reads,4)
        self.assertFalse(cap.closed)
    def test_requested_resolution_falls_back(self):
        cv=CV();bad=Capture(2);good=Capture(0)
        with patch.object(cv,'VideoCapture',side_effect=[bad,good]):
            cap,_=open_camera(cv,0)
        self.assertTrue(bad.closed)
        self.assertIs(cap,good)
        self.assertFalse(good.closed)
    def test_discovery_does_not_open_named_devices(self):
        cv=CV()
        with patch('camera.names',return_value=[CameraName(0,'Built-in',1200)]):
            devices=discover(cv)
        self.assertEqual(devices[0].name,'Built-in')
        self.assertEqual(cv.captures,[])
    def test_unavailable_preview_can_switch(self):
        cv=PreviewCV([ord('n'),13])
        device,cap=choose(cv,[Device(2,0,0,'Unavailable'),Device(3,0,0,'USB')])
        self.assertEqual(device.index,3)
        self.assertTrue(all(c.closed for c in cv.captures[:-1]))
        self.assertFalse(cap.closed)
    def test_unavailable_preview_can_retry(self):
        cv=PreviewCV([13,ord('r'),13])
        bad1,bad2,good=Capture(2),Capture(2),Capture(0)
        with patch.object(cv,'VideoCapture',side_effect=[bad1,bad2,good]):
            device,cap=choose(cv,[Device(0,0,0)])
        self.assertIs(cap,good)
        self.assertTrue(bad1.closed and bad2.closed)
        self.assertEqual(device.width,640)
