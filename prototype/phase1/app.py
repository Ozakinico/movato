"""Camera + audio integration spike. Run from prototype/phase1."""
import argparse
import time
import cv2
import numpy as np
from core import Session, Strike
from audio import Audio


def main():
    parser = argparse.ArgumentParser(description='movato Phase 1')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--keyboard', action='store_true', help='debug without camera')
    parser.add_argument('--rate', type=int, default=48000)
    parser.add_argument('--block', type=int, default=128)
    args = parser.parse_args()
    session, right, left = Session(), Strike(), Strike()
    cap = pose = None
    tracked = False
    frame_ms = 0.
    start_late_ms = None
    try:
        if not args.keyboard:
            import mediapipe as mp
            cap = cv2.VideoCapture(args.camera)
            if not cap.isOpened():
                raise RuntimeError('Cannot open camera. Check camera permission or --camera index.')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            pose = mp.solutions.pose.Pose(model_complexity=0, min_detection_confidence=.6,
                                          min_tracking_confidence=.6)
        with Audio(args.rate, args.block) as audio:
            print('Audio reported output latency:', audio.stream.latency, 'seconds')
            while True:
                hits = []
                if args.keyboard:
                    image = np.zeros((480, 640, 3), dtype=np.uint8)
                    now = time.monotonic()
                    session.pose(now, False, True)
                else:
                    ok, image = cap.read()
                    now = time.monotonic()
                    if not ok:
                        session.pose(now, False, False)
                        break
                    result = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    frame_ms = (time.monotonic()-now)*1000
                    lm = result.pose_landmarks.landmark if result.pose_landmarks else None
                    tracked = bool(lm and all(lm[i].visibility >= .65 for i in (11,12,16)))
                    ready = False
                    if tracked:
                        shoulders = (lm[11], lm[12])
                        # Normalize by visible shoulder width, relative to shoulder midpoint.
                        scale = max(.08, abs(shoulders[0].x-shoulders[1].x))
                        sy = (shoulders[0].y+shoulders[1].y)/2
                        left_ok = lm[15].visibility >= .65
                        ready = left_ok and lm[15].y < sy-.05*scale and lm[16].y < sy-.05*scale
                        hits.append(('kick', right.update(now, (lm[16].y-sy)/scale)))
                        hits.append(('snare', left.update(now, (lm[15].y-sy)/scale, left_ok)))
                        mp.solutions.drawing_utils.draw_landmarks(image, result.pose_landmarks,
                                                                 mp.solutions.pose.POSE_CONNECTIONS)
                    else:
                        right.update(now, 0, False)
                        left.update(now, 0, False)
                    session.pose(now, ready, tracked)
                    image = cv2.flip(image, 1)
                # Start only once after a confirmed cue and current tracking.
                if session.tick(time.monotonic()) == 'start':
                    start_late_ms = (time.monotonic()-session.deadline)*1000
                    audio.play('start')
                    print(f'Start: {session.bpm:.1f} BPM; main-loop enqueue lateness {start_late_ms:.1f} ms')
                for name, strength in hits:
                    if strength is None:
                        continue
                    # Only the right hand counts in; both hands play after start.
                    if name == 'kick' or session.state == 'PERFORMING':
                        if session.hit(now) == 'drum':
                            audio.play(name, strength)
                cv2.rectangle(image, (0,0), (image.shape[1],122), (25,25,25), -1)
                lines = [f'movato / phase 1  |  {session.state}',
                         f'Count: {len(session.taps)}/4  BPM: {session.bpm or 0:.1f}',
                         f'Pose: {tracked}  inference: {frame_ms:.1f}ms  audio flags: {audio.status_count}',
                         'Raise both hands, then 4 right-hand strikes. R: reset  Q: quit'
                         if not args.keyboard else 'A: arm  SPACE: tap/kick  S: snare  R: reset  Q: quit']
                for i,line in enumerate(lines):
                    cv2.putText(image, line, (10,25+i*27), cv2.FONT_HERSHEY_SIMPLEX,
                                .48, (235,235,235), 1, cv2.LINE_AA)
                cv2.imshow('movato / motion and audio probe', image)
                key = cv2.waitKey(1) & 0xff
                if key in (ord('q'),27):
                    break
                if key == ord('r'):
                    audio.reset()
                    session.reset()
                    right, left = Strike(), Strike()
                    start_late_ms = None
                if args.keyboard and key == ord('a') and session.state == 'STANDBY':
                    session.state, session.armed_at = 'ARMED', time.monotonic()
                if args.keyboard and key == 32:
                    if session.hit(time.monotonic()) == 'drum':
                        audio.play('kick', .8)
                if args.keyboard and key == ord('s') and session.state == 'PERFORMING':
                    audio.play('snare', .8)
    finally:
        if pose is not None:
            pose.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
