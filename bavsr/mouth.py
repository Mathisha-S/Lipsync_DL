"""Find the mouth in a video and return 96x96 grayscale crops at ~25 fps (what Auto-AVSR was trained on).

Lip tracker:
  * MediaPipe FaceMesh lip landmarks if the legacy `mp.solutions` API is installed (mediapipe==0.10.14, Python <= 3.11). Best.
  * Otherwise OpenCV's built-in Haar face detector, with the mouth position/size ESTIMATED from the face box. Works on any
    Python with no extra install, but is rougher: needs a clear, front-facing face.
The crop size follows the mouth width (so 1080p and 360p videos give the same framing), then is resized to 96x96.
"""
import cv2
import numpy as np

CROP = 96
CROP_PER_LIP_WIDTH = 1.8  # crop side = 1.8 x lip width (estimate of Auto-AVSR's mouth ROI framing)


def _mediapipe_tracker():
    try:
        import mediapipe as mp
        fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
        lip_idx = sorted({i for pair in mp.solutions.face_mesh.FACEMESH_LIPS for i in pair})
    except Exception:
        return None

    def track(bgr, gray):
        res = fm.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return None
        h, w = gray.shape
        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[lm[i].x * w, lm[i].y * h] for i in lip_idx])
        return pts[:, 0].mean(), pts[:, 1].mean(), pts[:, 0].max() - pts[:, 0].min()

    return track


def _haar_tracker():
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        raise RuntimeError("OpenCV's face detector file is missing (OpenCV 5 removed it). "
                           "Run: pip install \"opencv-python-headless<5\"")

    def track(bgr, gray):
        h, w = gray.shape
        s = min(1.0, 320.0 / w)  # detect on a small copy for speed
        small = cv2.resize(gray, None, fx=s, fy=s) if s < 1 else gray
        faces = cascade.detectMultiScale(small, 1.1, 5, minSize=(40, 40))
        if len(faces) == 0:
            return None
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3]) / s
        return fx + fw / 2, fy + 0.78 * fh, 0.45 * fw  # estimated mouth centre x, y and width

    return track


def crop_frames(frames, centers, widths, out=CROP):
    """frames: list of gray images; centers: (T,2) mouth centres; widths: (T,) lip widths -> (T,out,out) uint8."""
    result = []
    for g, (cx, cy), lw in zip(frames, centers, widths):
        h, w = g.shape
        side = int(np.clip(round(lw * CROP_PER_LIP_WIDTH), 24, min(h, w)))
        x0 = int(np.clip(round(cx - side / 2), 0, w - side))
        y0 = int(np.clip(round(cy - side / 2), 0, h - side))
        c = g[y0:y0 + side, x0:x0 + side]
        result.append(cv2.resize(c, (out, out), interpolation=cv2.INTER_AREA if side > out else cv2.INTER_LINEAR))
    return np.stack(result).astype(np.uint8)


def mouth_crops(video_path, max_seconds=12.0, target_fps=25.0):
    track = _mediapipe_tracker() or _haar_tracker()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    step = max(fps / target_fps, 1.0)  # drop frames of 30/50/60 fps video to approximate 25 fps
    frames, obs, idx, next_keep = [], [], 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx - 1 < next_keep:
            continue
        next_keep += step
        if len(frames) >= max_seconds * target_fps:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        obs.append(track(frame, gray))
        frames.append(gray)
    cap.release()
    found = [o for o in obs if o is not None]
    if not frames or len(found) < max(3, 0.3 * len(obs)):  # too few detections = not a usable face video
        return None
    last = found[0]
    filled = []
    for o in obs:  # carry the last detection over frames where the face was missed
        last = o if o is not None else last
        filled.append(last)
    arr = np.array(filled, dtype=np.float32)  # (T,3): cx, cy, width
    k = 5
    pad = np.pad(arr, ((k // 2, k // 2), (0, 0)), mode="edge")
    arr = np.stack([pad[i:i + k].mean(0) for i in range(len(arr))])
    return crop_frames(frames, arr[:, :2], arr[:, 2])
