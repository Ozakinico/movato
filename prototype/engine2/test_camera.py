import unittest
from camera import scan,open_camera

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
