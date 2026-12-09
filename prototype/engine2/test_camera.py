import unittest
from camera import scan,open_camera,choose,Device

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
    def VideoCapture(self,index):
        c=Capture(index);self.captures.append(c);return c

class CameraTests(unittest.TestCase):
    def test_scan_readable_only_and_releases(self):
        cv=CV()
        self.assertEqual([d.index for d in scan(cv,4)],[0,3])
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
        index,cap=choose(cv,[Device(0,640,480),Device(3,640,480)])
        self.assertEqual(index,3)
        self.assertTrue(cv.captures[0].closed)
        self.assertFalse(cap.closed)
        cap.release()
    def test_cancel_releases(self):
        cv=PreviewCV([27])
        self.assertIsNone(choose(cv,[Device(0,640,480)]))
        self.assertTrue(cv.captures[0].closed)
