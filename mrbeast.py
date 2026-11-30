"""
AR Super Mario - QR registration + FACE RECOGNITION + FINGER / FACE-PART control
--------------------------------------------------------------------------------
  Everything runs from one in-game MENU (mouse or keyboard):
    PLAY  |  REGISTER PLAYER (QR + face)  |  CREATE QR CODE  |  LEADERBOARD
  Your face logs you in; your best score is saved in players.json

CONTROLS  (every action has a FACE way and a FINGER way - use either one)
  MOVE    open palm, hand LEFT / RIGHT of the center lines   |  tilt HEAD left / right
  JUMP    open your MOUTH                                    |  PINCH thumb + index finger
  SPRINT  raise your EYEBROWS                                |  PEACE sign (index + middle)
  FIRE    WINK one eye                                       |  POINT with the index finger only
  STOP    closed FIST
  (you can use two hands: one moves, the other jumps / fires)

  Keyboard backup: arrows / A D move, SPACE / UP / W jump, SHIFT sprint, F fire
  C = camera preview on/off, H = help, R = restart, ESC = quit

Install:  pip install opencv-python mediapipe pygame numpy qrcode[pil]
          (if MediaPipe complains about 'solutions':  pip install mediapipe==0.10.14)

Tracking runs in its own thread, so the game stays at 60 FPS.
QR scanning has its OWN thread too and uses several tricks per frame (fast).
"""

import json
import math
import os
import random
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import pygame

try:
    import qrcode  # optional - falls back to OpenCV's built-in encoder
except ImportError:
    qrcode = None

# MediaPipe "solutions" (hands + face mesh). If it is missing, the camera and
# the QR code still work; only hand / face tracking is disabled.
try:
    import mediapipe as mp
    try:
        mp_solutions = mp.solutions
    except AttributeError:
        from mediapipe.python import solutions as mp_solutions
except Exception:
    mp_solutions = None

# ------------------------------------------------------------------ settings
PLAYERS_FILE = "players.json"
QR_FOLDER = "qr_codes"
CAMERA_INDEX = 0              # tried first; 0, 1, 2 are tried automatically

# --- control tuning (change these if a control is too easy / too hard) ---
MOUTH_OPEN = 0.06             # mouth opening that counts as JUMP (lower = easier)
TILT_DEG = 12                 # head tilt angle that counts as MOVE
BROW_RAISE = 1.22             # eyebrows must rise this much above normal = SPRINT
WINK_CLOSED, WINK_OPEN = 0.18, 0.24   # eye-aspect-ratio for the closed / open eye
PINCH_RATIO = 0.30            # thumb-index distance (vs hand size) that counts as PINCH
HAND_DEADZONE = (0.40, 0.60)  # hand x between these lines = no movement

FACE_SAMPLES = 20
FACE_TOLERANCE = 2.0          # face login: smaller = stricter
FACE_CONFIRM_FRAMES = 8

SW, SH = 800, 560
T = 40
ROWS = 14
W = 130

GRAVITY, MAX_FALL = 0.5, 14
JUMP_V, STOMP_V = -14.0, -8.0
ACCEL, FRICTION, MAX_SPEED, SPRINT_MULT = 0.55, 0.45, 4.8, 1.5

SOLID = set("#B?UP")


# ------------------------------------------------------------- QR generation
def save_qr(text, file_path):
    if qrcode is not None:
        qrcode.make(text).save(file_path)
    else:
        code = cv2.QRCodeEncoder.create().encode(text)
        code = cv2.resize(code, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST)
        code = cv2.copyMakeBorder(code, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
        cv2.imwrite(file_path, code)


def generate_qr():
    name = input("Enter player name: ").strip()
    if not name:
        print("Name cannot be empty.")
        return
    os.makedirs(QR_FOLDER, exist_ok=True)
    safe = "".join(c for c in name if c.isalnum() or c in " -_").strip()
    file_path = os.path.join(QR_FOLDER, f"{safe}.png")
    save_qr(name, file_path)
    print(f"QR Code saved to {file_path}")
    print("Now choose 'Register player' and show this QR code to the camera.")


# ------------------------------------------------------------ player database
def load_players():
    if not os.path.isfile(PLAYERS_FILE):
        return {}
    try:
        with open(PLAYERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_players(players):
    with open(PLAYERS_FILE, "w", encoding="utf-8") as f:
        json.dump(players, f)


def list_players():
    players = load_players()
    if not players:
        print("No registered players yet.")
        return
    for name, p in players.items():
        face = "face + QR" if p.get("sig") else "QR only"
        print(f"- {name}  ({face}, registered {p.get('registered', '?')}, best {p.get('best', 0)})")


# ------------------------------------------------------------ face signature
_KEEP = None


def face_signature(lm):
    """Position / scale / roll-free vector of the face shape (lips skipped)."""
    global _KEEP
    if _KEEP is None:
        lips = {i for pair in mp_solutions.face_mesh.FACEMESH_LIPS for i in pair}
        _KEEP = np.array([i for i in range(468) if i not in lips])
    pts = np.array([[p.x * 320, p.y * 240, p.z * 320] for p in lm[:468]], dtype=np.float32)
    pts -= pts[1]
    v = pts[263, :2] - pts[33, :2]
    ang = np.arctan2(v[1], v[0])
    c, s = np.cos(-ang), np.sin(-ang)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts[:, :2] = pts[:, :2] @ rot.T
    pts /= (np.linalg.norm(v) + 1e-6)
    return pts[_KEEP].ravel()


def match_player(sig, players):
    """Returns (name or None, closeness 0..1)."""
    scored = []
    for name, p in players.items():
        if not p.get("sig"):
            continue
        ref = np.asarray(p["sig"], dtype=np.float32)
        if ref.shape != sig.shape:
            continue
        dist = float(np.sqrt(np.mean((sig - ref) ** 2)))
        scored.append((dist / max(p.get("thr", 0.02), 1e-6), name))
    if not scored:
        return None, 0.0
    scored.sort()
    best_ratio, best_name = scored[0]
    closeness = max(0.0, 1.0 - best_ratio)
    if best_ratio >= 1.0:
        return None, closeness
    if len(scored) > 1 and scored[1][0] < best_ratio * 1.15:
        return None, closeness
    return best_name, closeness


# ---------------------------------------------- finger / face-part detection
def _d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))   # (tip, pip) of index..pinky


def fingers_up(lm):
    """[index, middle, ring, pinky] -> True when the finger is straight."""
    return [_d(lm[t], lm[0]) > _d(lm[p], lm[0]) * 1.05 for t, p in FINGERS]


def hand_gesture(lm):
    """PINCH / FIST / POINT / PEACE / OPEN / ? - works at any hand angle."""
    scale = _d(lm[0], lm[9]) + 1e-6
    if _d(lm[4], lm[8]) < PINCH_RATIO * scale:
        return "PINCH"
    up = fingers_up(lm)
    if not any(up):
        return "FIST"
    if up == [True, False, False, False]:
        return "POINT"
    if up == [True, True, False, False]:
        return "PEACE"
    if sum(up) >= 3:
        return "OPEN"
    return "?"


class FaceParts:
    """Mouth, head tilt, eyebrows and winks from face-mesh landmarks."""

    def __init__(self):
        self.brow_base = None
        self.wink_frames = 0

    @staticmethod
    def _pd(f, a, b):
        return math.hypot((f[a].x - f[b].x) * 320, (f[a].y - f[b].y) * 240)

    def _ear(self, f, ids):
        p1, p2, p3, p4, p5, p6 = ids
        return (self._pd(f, p2, p6) + self._pd(f, p3, p5)) / (2 * self._pd(f, p1, p4) + 1e-6)

    def update(self, f):
        face_h = self._pd(f, 10, 152) + 1e-6
        mouth = self._pd(f, 13, 14) / face_h

        a, b = (33, 263) if f[33].x <= f[263].x else (263, 33)
        tilt = math.degrees(math.atan2((f[b].y - f[a].y) * 240, (f[b].x - f[a].x) * 320))

        brow = (self._pd(f, 159, 105) + self._pd(f, 386, 334)) / 2 / face_h
        if self.brow_base is None:
            self.brow_base = brow
        raised = brow > self.brow_base * BROW_RAISE
        if not raised:
            self.brow_base = 0.97 * self.brow_base + 0.03 * brow

        er = self._ear(f, (33, 160, 158, 133, 153, 144))
        el = self._ear(f, (362, 385, 387, 263, 373, 380))
        wink = (er < WINK_CLOSED and el > WINK_OPEN) or (el < WINK_CLOSED and er > WINK_OPEN)
        self.wink_frames = self.wink_frames + 1 if wink else 0

        return dict(mouth=mouth > MOUTH_OPEN, tilt=tilt,
                    tilt_move=1 if tilt > TILT_DEG else -1 if tilt < -TILT_DEG else 0,
                    brow=raised, wink=self.wink_frames >= 2)


def open_camera():
    """Try several camera indexes / backends (Windows needs DSHOW sometimes)."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    indexes = [CAMERA_INDEX] + [i for i in (0, 1, 2) if i != CAMERA_INDEX]
    for idx in indexes:
        for be in backends:
            cap = cv2.VideoCapture(idx, be)
            if not cap.isOpened():
                cap.release()
                continue
            for _ in range(10):                       # first frames can fail
                ok, _frame = cap.read()
                if ok:
                    print(f"Camera opened (index {idx}).")
                    return cap
                time.sleep(0.05)
            cap.release()
    return None


# ----------------------------------------------------------- fast QR scanner
# Each frame the scanner tries a different trick, so a code is caught fast
# even with glare, small size or a blurry phone screen.
QR_PLAN = ("raw", "clahe", "roi", "raw2", "small", "big", "sharp", "clahe2")


class QRScanner(threading.Thread):
    """Reads QR codes in its OWN thread, so it never slows the game or tracking.
    Tricks: OpenCV's fast ArUco-based QR detector, contrast boost, zoom in/out,
    sharpen, and cropping + enlarging the area around a QR it already sees."""

    def __init__(self, tracker):
        super().__init__(daemon=True)
        self.tracker = tracker
        self.running = True
        self.box, self.box_time = None, 0.0     # last outline seen (camera pixels)

    @staticmethod
    def _decode(det, img, scale=1.0, offset=(0, 0)):
        try:
            data, pts, _ = det.detectAndDecode(img)
        except cv2.error:
            return "", None
        if pts is not None and np.size(pts) >= 8:
            pts = pts.reshape(-1, 2) / scale + np.array(offset, dtype=np.float32)
        else:
            pts = None
        return data, pts

    def run(self):
        try:
            main_det = cv2.QRCodeDetectorAruco()     # OpenCV 4.8+: faster + more robust
        except Exception:
            main_det = cv2.QRCodeDetector()
        classic = cv2.QRCodeDetector()
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        k, last_seq = 0, -1

        while self.running:
            tr = self.tracker
            raw, seq = tr.raw, tr.raw_seq
            if not tr.scan_qr or raw is None or seq == last_seq:
                time.sleep(0.004)
                continue
            last_seq = seq
            try:
                gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
                step = QR_PLAN[k % len(QR_PLAN)]
                k += 1
                now = time.time()
                data, pts = "", None

                if step == "raw":
                    data, pts = self._decode(main_det, gray)
                elif step == "clahe":
                    data, pts = self._decode(main_det, clahe.apply(gray))
                elif step == "raw2":
                    data, pts = self._decode(classic, gray)
                elif step == "clahe2":
                    data, pts = self._decode(classic, clahe.apply(gray))
                elif step == "small":
                    img = cv2.resize(gray, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
                    data, pts = self._decode(main_det, img, 0.6)
                elif step == "big":
                    img = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
                    data, pts = self._decode(main_det, img, 1.5)
                elif step == "sharp":
                    img = cv2.addWeighted(gray, 1.7, cv2.GaussianBlur(gray, (0, 0), 3), -0.7, 0)
                    data, pts = self._decode(main_det, img)
                else:  # "roi": zoom into the QR we already see
                    box = self.box
                    if box is not None and now - self.box_time < 0.8:
                        h, w = gray.shape[:2]
                        (x0, y0), (x1, y1) = box.min(axis=0), box.max(axis=0)
                        mx, my = (x1 - x0) * 0.4 + 10, (y1 - y0) * 0.4 + 10
                        x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
                        x1, y1 = int(min(w, x1 + mx)), int(min(h, y1 + my))
                        if x1 - x0 > 20 and y1 - y0 > 20:
                            crop = gray[y0:y1, x0:x1]
                            s = 320.0 / max(crop.shape[:2])
                            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
                            data, pts = self._decode(main_det, crop, s, (x0, y0))
                    else:
                        data, pts = self._decode(main_det, gray)

                if pts is not None:
                    self.box, self.box_time = pts, now
                if data and data.strip():
                    with tr.lock:
                        tr.state["qr"] = data.strip()
            except Exception:
                time.sleep(0.01)


# ------------------------------------------------- camera / tracking (thread)
class Tracker(threading.Thread):
    """Camera + hands + face in a background thread (QR has its own thread)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.running = True
        self.scan_qr = True      # QR scanning on/off
        self.want_sig = True     # face signature on/off (login / register)
        self.want_pose = True    # hands + face tracking on/off (off = faster QR)
        self.raw, self.raw_seq = None, 0
        self.qr = QRScanner(self)
        self.state = dict(move=0, jump=False, sprint=False, fire=False,
                          hands=0, face=False, hand_g="-", face_g="-",
                          qr=None, qr_seen=False, qr_size=0, sig=None, preview=None,
                          frame_id=0, error=None, warning=None)

    def stop(self):
        self.running = False
        self.qr.running = False

    def clear_qr(self):
        with self.lock:
            self.state["qr"] = None

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def run(self):
        self.qr.start()
        try:
            self._loop()
        except Exception as exc:                      # never die silently
            with self.lock:
                self.state["error"] = f"Tracking stopped: {exc}"
            print("Tracker error:", repr(exc))
        finally:
            self.qr.running = False

    def _loop(self):
        cap = open_camera()
        if cap is None:
            with self.lock:
                self.state["error"] = ("Camera not found. Close other apps that use it "
                                       "(Zoom, Teams, Camera app, browser tabs), check "
                                       "Settings > Privacy > Camera, or change CAMERA_INDEX.")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

        hands = face = None
        if mp_solutions is not None:
            hands = mp_solutions.hands.Hands(
                max_num_hands=2, model_complexity=0,
                min_detection_confidence=0.6, min_tracking_confidence=0.5)
            face = mp_solutions.face_mesh.FaceMesh(
                max_num_faces=1, refine_landmarks=False,
                min_detection_confidence=0.6, min_tracking_confidence=0.5)
        else:
            with self.lock:
                self.state["warning"] = ("MediaPipe 'solutions' not found: camera + QR work, "
                                         "but hands/face tracking is off. "
                                         "Run: pip install mediapipe==0.10.14")

        parts = FaceParts()
        hx = [0.5, 0.5]
        frame_id = fails = 0

        while self.running:
            ok, raw = cap.read()
            if not ok:
                fails += 1
                if fails > 100:
                    with self.lock:
                        self.state["error"] = "Camera stopped sending images."
                    break
                time.sleep(0.01)
                continue
            fails = 0
            h0, w0 = raw.shape[:2]
            self.raw, self.raw_seq = raw, self.raw_seq + 1      # for the QR thread

            frame = cv2.flip(raw, 1)                  # mirror for the player
            rgb = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB)

            # QR outline (the QR thread works on the un-mirrored image)
            qr_seen, qr_size = False, 0
            box = self.qr.box
            if self.scan_qr and box is not None and time.time() - self.qr.box_time < 0.4:
                qr_seen = True
                qr_size = int(np.ptp(box, axis=0).max())
                poly = np.array([[(w0 - x) * 320 / w0, y * 240 / h0] for x, y in box],
                                dtype=np.int32)
                cv2.polylines(rgb, [poly], True, (255, 230, 0), 3)

            move = 0
            jump = sprint = fire = False
            gestures, face_g, face_seen, sig = [], [], False, None
            n_hands = 0

            if hands is not None and self.want_pose:
                rgb.flags.writeable = False
                hres = hands.process(rgb)
                fres = face.process(rgb)
                rgb.flags.writeable = True

                # ---------------- fingers ----------------
                if hres.multi_hand_landmarks:
                    for i, hl in enumerate(hres.multi_hand_landmarks[:2]):
                        lm = hl.landmark
                        n_hands += 1
                        g = hand_gesture(lm)
                        gestures.append(g)
                        up = fingers_up(lm)
                        for k, (tip, _p) in enumerate(FINGERS):
                            cv2.circle(rgb, (int(lm[tip].x * 320), int(lm[tip].y * 240)), 5,
                                       (60, 255, 60) if up[k] else (255, 60, 60), -1)
                        cv2.circle(rgb, (int(lm[4].x * 320), int(lm[4].y * 240)), 5,
                                   (255, 255, 0) if g == "PINCH" else (255, 255, 255), -1)
                        hx[i] = 0.6 * hx[i] + 0.4 * lm[9].x
                        if g == "OPEN" and move == 0:
                            if hx[i] < HAND_DEADZONE[0]:
                                move = -1
                            elif hx[i] > HAND_DEADZONE[1]:
                                move = 1
                        jump |= g == "PINCH"
                        sprint |= g == "PEACE"
                        fire |= g == "POINT"

                # ---------------- face parts ----------------
                if fres.multi_face_landmarks:
                    f = fres.multi_face_landmarks[0].landmark
                    face_seen = True
                    fp = parts.update(f)
                    if fp["tilt_move"]:
                        face_g.append("TILT-R" if fp["tilt_move"] > 0 else "TILT-L")
                        if move == 0:
                            move = fp["tilt_move"]
                    if fp["mouth"]:
                        face_g.append("MOUTH")
                        jump = True
                    if fp["brow"]:
                        face_g.append("BROW")
                        sprint = True
                    if fp["wink"]:
                        face_g.append("WINK")
                        fire = True
                    if self.want_sig:
                        sig = face_signature(f)
                    for idx, col in ((13, (255, 60, 60) if fp["mouth"] else (255, 255, 255)),
                                     (14, (255, 60, 60) if fp["mouth"] else (255, 255, 255)),
                                     (105, (255, 160, 0) if fp["brow"] else (255, 255, 255)),
                                     (334, (255, 160, 0) if fp["brow"] else (255, 255, 255)),
                                     (159, (0, 220, 255) if fp["wink"] else (255, 255, 255)),
                                     (386, (0, 220, 255) if fp["wink"] else (255, 255, 255)),
                                     (33, (255, 255, 255)), (263, (255, 255, 255))):
                        cv2.circle(rgb, (int(f[idx].x * 320), int(f[idx].y * 240)), 3, col, -1)

                for x in (int(HAND_DEADZONE[0] * 320), int(HAND_DEADZONE[1] * 320)):
                    cv2.line(rgb, (x, 0), (x, 240), (255, 255, 255), 1)

            frame_id += 1
            with self.lock:
                s = self.state
                s.update(move=move, jump=jump, sprint=sprint, fire=fire,
                         hands=n_hands, face=face_seen,
                         hand_g="/".join(gestures) or "-",
                         face_g=",".join(face_g) or "-",
                         qr_seen=qr_seen, qr_size=qr_size, sig=sig,
                         preview=rgb, frame_id=frame_id)

        cap.release()
        if hands:
            hands.close()
        if face:
            face.close()


# ---------------------------------------------------------------------- level
def build_level():
    grid = [[" "] * W for _ in range(ROWS)]

    gaps = [(22, 24), (45, 48), (70, 73), (95, 98)]
    for x in range(W):
        if any(a <= x < b for a, b in gaps):
            continue
        grid[12][x] = "#"
        grid[13][x] = "#"

    platforms = [(8, 8, "B?B"), (12, 5, "BBB"), (21, 8, "?"), (30, 8, "B?B?B"),
                 (35, 5, "BBBB"), (50, 8, "BB?BB"), (56, 5, "?B?"), (64, 8, "???"),
                 (68, 5, "BBB"), (76, 8, "B?B"), (82, 5, "BBBBB"), (92, 8, "?"),
                 (102, 8, "B?B"), (106, 5, "BBB")]
    coins = []
    for x, row, text in platforms:
        for i, ch in enumerate(text):
            grid[row][x + i] = ch
            coins.append((x + i, row - 1))
    for a, b in gaps:
        for x in range(a, b):
            coins.append((x, 9))

    for x, h in [(28, 2), (41, 3), (60, 2), (80, 3), (88, 2), (110, 2)]:
        for r in range(12 - h, 12):
            grid[r][x] = grid[r][x + 1] = "P"

    for i in range(5):
        for r in range(11 - i, 12):
            grid[r][W - 14 + i] = "#"
    for r in range(2, 12):
        grid[r][W - 6] = "F"

    goombas = [18, 26, 36, 44, 52, 62, 68, 78, 90, 100, 106]
    return grid, coins, goombas


CHECKPOINTS = [2, 25, 50, 74, 100]


def is_solid(grid, tx, ty):
    if tx < 0 or tx >= W:
        return True
    if ty < 0 or ty >= ROWS:
        return False
    return grid[ty][tx] in SOLID


class Body:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = float(x), float(y), w, h
        self.vx = self.vy = 0.0
        self.life = 0

    @property
    def rect(self):
        return pygame.Rect(int(self.x), int(self.y), self.w, self.h)


def move_body(b, grid):
    """Move with tile collision. Returns (on_ground, hit_wall, bumped_tiles)."""
    b.x += b.vx
    hit = False
    for ty in range(int(b.y // T), int((b.y + b.h - 1) // T) + 1):
        for tx in range(int(b.x // T), int((b.x + b.w - 1) // T) + 1):
            if is_solid(grid, tx, ty):
                if b.vx > 0:
                    b.x = tx * T - b.w
                elif b.vx < 0:
                    b.x = (tx + 1) * T
                hit = True

    b.y += b.vy
    ground, bumped = False, []
    for ty in range(int(b.y // T), int((b.y + b.h - 1) // T) + 1):
        for tx in range(int(b.x // T), int((b.x + b.w - 1) // T) + 1):
            if is_solid(grid, tx, ty):
                if b.vy > 0:
                    b.y = ty * T - b.h
                    ground = True
                elif b.vy < 0:
                    b.y = (ty + 1) * T
                    bumped.append((tx, ty))
    if ground or bumped:
        b.vy = 0.0
    return ground, hit, bumped


# -------------------------------------------------------------------- drawing
def make_tiles(font):
    tiles = {}
    s = pygame.Surface((T, T))
    s.fill((170, 80, 30))
    pygame.draw.rect(s, (60, 170, 50), (0, 0, T, 10))
    pygame.draw.rect(s, (120, 55, 20), (0, 0, T, T), 2)
    tiles["#"] = s

    s = pygame.Surface((T, T))
    s.fill((200, 90, 50))
    for y in (0, 13, 26):
        pygame.draw.line(s, (90, 35, 15), (0, y), (T, y), 2)
    for y, off in ((0, 20), (13, 8), (26, 20)):
        pygame.draw.line(s, (90, 35, 15), (off, y), (off, y + 13), 2)
    pygame.draw.rect(s, (90, 35, 15), (0, 0, T, T), 2)
    tiles["B"] = s

    s = pygame.Surface((T, T))
    s.fill((250, 190, 40))
    pygame.draw.rect(s, (150, 90, 10), (0, 0, T, T), 3)
    q = font.render("?", True, (255, 255, 255))
    s.blit(q, q.get_rect(center=(T // 2, T // 2)))
    tiles["?"] = s

    s = pygame.Surface((T, T))
    s.fill((130, 90, 60))
    pygame.draw.rect(s, (80, 55, 35), (0, 0, T, T), 3)
    tiles["U"] = s

    s = pygame.Surface((T, T))
    s.fill((40, 170, 70))
    pygame.draw.rect(s, (20, 100, 40), (0, 0, T, T), 3)
    pygame.draw.line(s, (120, 230, 140), (8, 4), (8, T - 4), 4)
    tiles["P"] = s
    return tiles


def draw_player(surf, r, facing, blink):
    if blink:
        return
    pygame.draw.rect(surf, (30, 60, 200), (r.x + 4, r.y + 22, r.w - 8, 16))
    pygame.draw.rect(surf, (220, 40, 40), (r.x, r.y + 14, r.w, 10))
    pygame.draw.rect(surf, (250, 200, 160), (r.x + 4, r.y + 4, r.w - 8, 14))
    pygame.draw.rect(surf, (220, 40, 40), (r.x + 2, r.y, r.w - 4, 6))
    brim_x = r.x + r.w - 6 if facing > 0 else r.x - 2
    pygame.draw.rect(surf, (220, 40, 40), (brim_x, r.y + 4, 8, 4))
    eye_x = r.x + r.w - 11 if facing > 0 else r.x + 8
    pygame.draw.rect(surf, (0, 0, 0), (eye_x, r.y + 8, 3, 4))
    pygame.draw.rect(surf, (90, 50, 20), (r.x + 2, r.y + 36, 10, 4))
    pygame.draw.rect(surf, (90, 50, 20), (r.x + r.w - 12, r.y + 36, 10, 4))


def draw_goomba(surf, r):
    pygame.draw.ellipse(surf, (150, 90, 40), (r.x, r.y, r.w, r.h - 8))
    pygame.draw.rect(surf, (250, 220, 170), (r.x + 6, r.y + r.h - 14, r.w - 12, 8))
    pygame.draw.ellipse(surf, (60, 30, 10), (r.x + 2, r.y + r.h - 8, 14, 8))
    pygame.draw.ellipse(surf, (60, 30, 10), (r.x + r.w - 16, r.y + r.h - 8, 14, 8))
    pygame.draw.rect(surf, (255, 255, 255), (r.x + 7, r.y + 9, 7, 8))
    pygame.draw.rect(surf, (255, 255, 255), (r.x + r.w - 14, r.y + 9, 7, 8))
    pygame.draw.rect(surf, (0, 0, 0), (r.x + 10, r.y + 12, 3, 4))
    pygame.draw.rect(surf, (0, 0, 0), (r.x + r.w - 13, r.y + 12, 3, 4))


# ======================================================================= UI KIT
PAL = dict(
    ink=(255, 255, 255), muted=(176, 182, 214), dim=(104, 110, 150),
    gold=(255, 208, 64), red=(240, 72, 60), green=(72, 214, 120),
    blue=(86, 160, 255), orange=(255, 150, 52), purple=(170, 110, 255),
)
AVATARS = [PAL["red"], PAL["blue"], PAL["green"], PAL["orange"], PAL["purple"]]


def mix(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def wrap_text(text, max_chars=40):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > max_chars:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


class UI:
    """Fonts, colors and drawing helpers shared by every screen."""

    def __init__(self):
        face = "segoeui,calibri,helvetica,arial"

        def mk(size, bold=True):
            return pygame.font.SysFont(face, size, bold=bold)

        self.title, self.h1, self.h2 = mk(64), mk(36), mk(26)
        self.num, self.body = mk(22), mk(20, False)
        self.small, self.tiny = mk(16), mk(13)
        self.tiles = make_tiles(self.h2)
        self.t0 = time.time()
        self.fade = 255
        self._fade_surf = pygame.Surface((SW, SH))
        self._fade_surf.fill((0, 0, 0))

        self.bg = pygame.Surface((SW, SH))                  # night-sky gradient
        top, bot = (18, 22, 58), (108, 64, 142)
        for y in range(SH):
            pygame.draw.line(self.bg, mix(top, bot, y / SH), (0, y), (SW, y))
        rnd = random.Random(7)
        self.stars = [(rnd.randrange(SW), rnd.randrange(0, 330), rnd.choice((1, 1, 2)),
                       rnd.random() * 6) for _ in range(70)]
        self.clouds = [(rnd.randrange(SW + 300), rnd.randrange(40, 300),
                        rnd.uniform(8, 22), rnd.uniform(0.7, 1.3)) for _ in range(6)]

    def now(self):
        return time.time() - self.t0

    # ---------------------------------------------------------- backgrounds
    def backdrop(self, screen, ground=True, mascots=False):
        t = self.now()
        screen.blit(self.bg, (0, 0))
        for x, y, r, ph in self.stars:
            b = int(150 + 100 * math.sin(t * 2 + ph))
            pygame.draw.circle(screen, (b, b, min(255, b + 20)), (x, y), r)
        for cx, cy, sp, sc in self.clouds:
            x = int((cx + t * sp) % (SW + 300)) - 150
            w, h = int(110 * sc), int(32 * sc)
            pygame.draw.ellipse(screen, (86, 80, 150), (x, cy, w, h))
            pygame.draw.ellipse(screen, (86, 80, 150), (x + w // 4, cy - h // 2, w // 2, h))
        if ground:
            off = int(t * 70) % T
            for i in range(-1, SW // T + 2):
                screen.blit(self.tiles["#"], (i * T - off, SH - 2 * T))
                screen.blit(self.tiles["U"], (i * T - off, SH - T))
        if mascots:
            bob = int(abs(math.sin(t * 9)) * 5)
            draw_player(screen, pygame.Rect(96, SH - 2 * T - 38 - bob, 30, 38), 1, False)
            draw_goomba(screen, pygame.Rect(690 + int(6 * math.sin(t * 3)), SH - 2 * T - 36, 36, 36))

    def draw_fade(self, screen):
        if self.fade > 0:
            self._fade_surf.set_alpha(self.fade)
            screen.blit(self._fade_surf, (0, 0))
            self.fade = max(0, self.fade - 22)

    # ---------------------------------------------------------------- text
    def text(self, surf, font, s, color, pos, anchor="topleft", shadow=True):
        img = font.render(s, True, color)
        r = img.get_rect(**{anchor: pos})
        if shadow:
            sh = font.render(s, True, (0, 0, 0))
            sh.set_alpha(120)
            surf.blit(sh, r.move(0, 2))
        surf.blit(img, r)
        return r

    def outline_text(self, surf, font, s, color, outline, pos, anchor="center", w=4):
        base = font.render(s, True, color)
        edge = font.render(s, True, outline)
        r = base.get_rect(**{anchor: pos})
        for dx, dy in ((-w, 0), (w, 0), (0, -w), (0, w), (-w, -w), (w, -w), (-w, w), (w, w), (0, w + 3)):
            surf.blit(edge, r.move(dx, dy))
        surf.blit(base, r)
        return r

    # --------------------------------------------------------------- shapes
    def panel(self, surf, rect, radius=18, fill=(255, 255, 255, 24),
              border=(255, 255, 255, 50), shadow=True):
        rect = pygame.Rect(rect)
        if shadow:
            s = pygame.Surface((rect.w + 16, rect.h + 16), pygame.SRCALPHA)
            pygame.draw.rect(s, (0, 0, 0, 70), (8, 11, rect.w, rect.h), border_radius=radius)
            surf.blit(s, (rect.x - 8, rect.y - 8))
        p = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(p, fill, p.get_rect(), border_radius=radius)
        if border:
            pygame.draw.rect(p, border, p.get_rect(), 2, border_radius=radius)
        surf.blit(p, rect)

    def keycap_w(self, label):
        return max(26, self.tiny.size(label)[0] + 16)

    def keycap(self, surf, label, x, y):
        w, h = self.keycap_w(label), 22
        pygame.draw.rect(surf, (40, 44, 82), (x, y + 3, w, h), border_radius=6)
        pygame.draw.rect(surf, (236, 238, 252), (x, y, w, h), border_radius=6)
        img = self.tiny.render(label, True, (30, 34, 66))
        surf.blit(img, img.get_rect(center=(x + w // 2, y + h // 2)))
        return w

    def chip(self, surf, s, color, center, font=None, dot=True):
        font = font or self.small
        img = font.render(s, True, PAL["ink"])
        w, h = img.get_width() + (38 if dot else 26), 30
        rect = pygame.Rect(0, 0, w, h)
        rect.center = center
        self.panel(surf, rect, 15, fill=(*color, 70), border=(*color, 210), shadow=False)
        if dot:
            pygame.draw.circle(surf, color, (rect.x + 16, rect.centery), 5)
        surf.blit(img, (rect.x + (28 if dot else 13), rect.centery - img.get_height() // 2))
        return rect

    def bar(self, surf, rect, frac, color=None):
        rect = pygame.Rect(rect)
        color = color or PAL["green"]
        pygame.draw.rect(surf, (10, 12, 34), rect, border_radius=rect.h // 2)
        fw = int(rect.w * max(0.0, min(1.0, frac)))
        if fw > 0:
            pygame.draw.rect(surf, color, (rect.x, rect.y, max(fw, rect.h), rect.h),
                             border_radius=rect.h // 2)
        pygame.draw.rect(surf, (255, 255, 255), rect, 1, border_radius=rect.h // 2)

    def heart(self, surf, cx, cy, s, color):
        r = int(s * 0.28)
        pygame.draw.circle(surf, color, (int(cx - s * 0.25), int(cy - s * 0.12)), r)
        pygame.draw.circle(surf, color, (int(cx + s * 0.25), int(cy - s * 0.12)), r)
        pygame.draw.polygon(surf, color, [(cx - s * 0.5, cy - s * 0.02), (cx + s * 0.5, cy - s * 0.02),
                                          (cx, cy + s * 0.55)])

    def coin_icon(self, surf, cx, cy):
        pygame.draw.ellipse(surf, (200, 150, 0), (cx - 8, cy - 10, 16, 20))
        pygame.draw.ellipse(surf, PAL["gold"], (cx - 6, cy - 9, 12, 18))
        pygame.draw.line(surf, (200, 150, 0), (cx, cy - 5), (cx, cy + 5), 2)

    def avatar(self, surf, name, center, r):
        col = AVATARS[sum(map(ord, name)) % len(AVATARS)]
        pygame.draw.circle(surf, (0, 0, 0), (center[0], center[1] + 2), r)
        pygame.draw.circle(surf, col, center, r)
        pygame.draw.circle(surf, (255, 255, 255), center, r, 2)
        f = self.h2 if r > 22 else self.small
        img = f.render((name[:1] or "?").upper(), True, (255, 255, 255))
        surf.blit(img, img.get_rect(center=center))

    def hint_bar(self, screen, items):
        gap, pad = 22, 16
        widths = [self.keycap_w(k) + 8 + self.small.size(l)[0] for k, l in items]
        rect = pygame.Rect(0, 0, sum(widths) + gap * (len(items) - 1) + 2 * pad, 36)
        rect.center = (SW // 2, SH - 34)
        self.panel(screen, rect, 18, fill=(8, 10, 30, 210), border=(255, 255, 255, 40))
        x = rect.x + pad
        for (k, label), w in zip(items, widths):
            kw = self.keycap(screen, k, x, rect.centery - 11)
            self.text(screen, self.small, label, PAL["muted"], (x + kw + 8, rect.centery),
                      "midleft", False)
            x += w + gap

    def camera(self, screen, cache, t, rect, scanning=False):
        """Rounded camera view with LIVE badge and (optional) QR scan guides."""
        self.panel(screen, rect.inflate(16, 16), 26, fill=(8, 10, 30, 215),
                   border=(255, 255, 255, 70))
        img = cache.get(t)
        if img:
            screen.blit(img, rect)
            if int(self.now() * 2) % 2 == 0:
                pygame.draw.circle(screen, PAL["red"], (rect.x + 24, rect.y + 24), 6)
            self.text(screen, self.tiny, "LIVE", PAL["ink"], (rect.x + 36, rect.y + 17))
        else:
            pygame.draw.rect(screen, (26, 30, 64), rect, border_radius=18)
            if t["error"]:
                pygame.draw.circle(screen, PAL["red"], (rect.centerx, rect.y + 90), 28)
                self.text(screen, self.h1, "!", PAL["ink"], (rect.centerx, rect.y + 90),
                          "center", False)
                for i, line in enumerate(wrap_text(t["error"], 44)):
                    self.text(screen, self.small, line, PAL["muted"],
                              (rect.centerx, rect.y + 142 + i * 22), "center", False)
            else:
                a = self.now() * 4
                spin = pygame.Rect(rect.centerx - 28, rect.centery - 52, 56, 56)
                pygame.draw.arc(screen, PAL["gold"], spin, a, a + 4.2, 5)
                self.text(screen, self.body, "Starting camera...", PAL["muted"],
                          (rect.centerx, rect.centery + 24), "center", False)
        if scanning and img:
            inset, ln = 16, 34
            x0, y0, x1, y1 = rect.x + inset, rect.y + inset, rect.right - inset, rect.bottom - inset
            for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
                pygame.draw.line(screen, PAL["gold"], (cx, cy), (cx + dx * ln, cy), 4)
                pygame.draw.line(screen, PAL["gold"], (cx, cy), (cx, cy + dy * ln), 4)
            y = int(y0 + ((self.now() * 0.9) % 1.0) * (y1 - y0))
            glow = pygame.Surface((x1 - x0, 14), pygame.SRCALPHA)
            glow.fill((72, 214, 120, 45))
            screen.blit(glow, (x0, y - 7))
            pygame.draw.line(screen, PAL["green"], (x0, y), (x1, y), 2)


class PreviewCache:
    """Camera frame -> rounded pygame surface, rebuilt only when a new frame arrives."""

    def __init__(self, size, radius=18):
        self.size, self.radius, self.fid, self.surf, self.mask = size, radius, -1, None, None

    def get(self, t):
        if t["preview"] is None:
            return None
        if t["frame_id"] != self.fid:
            arr = t["preview"]
            img = pygame.image.frombuffer(arr.tobytes(), (arr.shape[1], arr.shape[0]), "RGB")
            img = pygame.transform.smoothscale(img, self.size)
            if self.mask is None:
                self.mask = pygame.Surface(self.size, pygame.SRCALPHA)
                pygame.draw.rect(self.mask, (255, 255, 255, 255), self.mask.get_rect(),
                                 border_radius=self.radius)
            out = pygame.Surface(self.size, pygame.SRCALPHA)
            out.blit(img, (0, 0))
            out.blit(self.mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
            self.surf, self.fid = out, t["frame_id"]
        return self.surf


def qr_hint(t):
    """Live advice while a QR code is in view but not read yet."""
    if not t["qr_seen"]:
        return None
    if 0 < t["qr_size"] < 90:
        return "QR found - move it a little closer"
    if t["qr_size"] > 430:
        return "QR found - move it a little back"
    return "QR found - hold steady..."


def flash_welcome(screen, clock, ui, name, frames=28):
    for _ in range(frames):
        pygame.event.pump()
        ui.backdrop(screen)
        card = pygame.Rect(SW // 2 - 210, 150, 420, 230)
        ui.panel(screen, card, 26, fill=(12, 14, 40, 225), border=(*PAL["green"], 220))
        ui.avatar(screen, name, (SW // 2, 232), 38)
        ui.text(screen, ui.small, "WELCOME", PAL["green"], (SW // 2, 292), "center")
        ui.text(screen, ui.h1, name[:18], PAL["ink"], (SW // 2, 330), "center")
        pygame.display.flip()
        clock.tick(60)


# --------------------------------------------------------------------- screens
MENU_ITEMS = (
    ("play", "PLAY", "Log in with your face or QR card"),
    ("register", "REGISTER PLAYER", "Scan your QR, then learn your face"),
    ("qr", "CREATE QR CODE", "Make a QR card for a player"),
    ("board", "LEADERBOARD", "Best scores of every player"),
    ("quit", "QUIT", "See you next time"),
)


def main_menu(screen, clock, ui, players):
    sel, n = 0, len(MENU_ITEMS)
    rects = [pygame.Rect(SW // 2 - 200, 142 + i * 64, 400, 56) for i in range(n)]
    ui.fade = 255
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise SystemExit
            if e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_UP, pygame.K_w):
                    sel = (sel - 1) % n
                elif e.key in (pygame.K_DOWN, pygame.K_s):
                    sel = (sel + 1) % n
                elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    return MENU_ITEMS[sel][0]
                elif e.key == pygame.K_ESCAPE:
                    return "quit"
                elif pygame.K_1 <= e.key <= pygame.K_5:
                    return MENU_ITEMS[e.key - pygame.K_1][0]
            if e.type == pygame.MOUSEMOTION:
                for i, r in enumerate(rects):
                    if r.collidepoint(e.pos):
                        sel = i
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                for i, r in enumerate(rects):
                    if r.collidepoint(e.pos):
                        return MENU_ITEMS[i][0]

        t = ui.now()
        ui.backdrop(screen, mascots=True)
        ui.outline_text(screen, ui.title, "AR SUPER MARIO", PAL["gold"], (122, 26, 26),
                        (SW // 2, 62 + int(4 * math.sin(t * 2))))
        for label, col, dx in (("FACE", PAL["blue"], -104), ("HAND", PAL["green"], 0),
                               ("QR", PAL["orange"], 104)):
            ui.chip(screen, label, col, (SW // 2 + dx, 118), ui.small)

        for i, (key, label, desc) in enumerate(MENU_ITEMS):
            r, active = rects[i], i == sel
            if active:
                ui.panel(screen, r.inflate(12, 12), 22, fill=(255, 208, 64, 45), border=None,
                         shadow=False)
                ui.panel(screen, r, 16, fill=(255, 208, 64, 240), border=(255, 255, 255, 220))
                fg, sub = (44, 30, 8), (96, 72, 20)
            else:
                ui.panel(screen, r, 16, fill=(12, 14, 40, 175), border=(255, 255, 255, 40))
                fg, sub = PAL["ink"], PAL["muted"]
            ui.keycap(screen, str(i + 1), r.x + 14, r.centery - 11)
            ui.text(screen, ui.h2, label, fg, (r.x + 56, r.y + 4), shadow=False)
            ui.text(screen, ui.tiny, desc, sub, (r.x + 56, r.y + 35), shadow=False)
            if active:
                ax = r.right - 30 + int(3 * math.sin(t * 8))
                pygame.draw.polygon(screen, fg, [(ax, r.centery - 9), (ax, r.centery + 9),
                                                 (ax + 14, r.centery)])
        ui.text(screen, ui.tiny, f"UP / DOWN to choose  -  ENTER to select  -  or click   |   "
                                 f"{len(players)} player(s) registered",
                PAL["muted"], (SW // 2, 462), "center")
        ui.draw_fade(screen)
        pygame.display.flip()
        clock.tick(60)


def qr_screen(screen, clock, ui, players):
    """Type a name -> a QR card is created and saved (and shown on screen)."""
    name, shown_name, shown_path, qr_img = "", "", "", None
    ui.fade = 255
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise SystemExit
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return
                if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and name.strip():
                    os.makedirs(QR_FOLDER, exist_ok=True)
                    safe = "".join(c for c in name if c.isalnum() or c in " -_").strip() or "player"
                    shown_path = os.path.join(QR_FOLDER, f"{safe}.png")
                    save_qr(name.strip(), shown_path)
                    qr_img = pygame.transform.scale(pygame.image.load(shown_path).convert(), (250, 250))
                    shown_name, name = name.strip(), ""
                elif e.key == pygame.K_BACKSPACE:
                    name = name[:-1]
                elif e.unicode and e.unicode.isprintable() and len(name) < 22 \
                        and (e.unicode.isalnum() or e.unicode in " -_"):
                    name += e.unicode

        ui.backdrop(screen)
        ui.text(screen, ui.h1, "CREATE QR CARD", PAL["ink"], (30, 24))
        ui.text(screen, ui.small, "Each player needs their own QR card to register and log in.",
                PAL["muted"], (30, 66))

        left = pygame.Rect(30, 110, 400, 210)
        ui.panel(screen, left, 22, fill=(12, 14, 40, 190))
        ui.text(screen, ui.small, "PLAYER NAME", PAL["gold"], (left.x + 22, left.y + 20))
        box = pygame.Rect(left.x + 22, left.y + 50, left.w - 44, 56)
        pygame.draw.rect(screen, (10, 12, 34), box, border_radius=14)
        pygame.draw.rect(screen, PAL["gold"], box, 2, border_radius=14)
        shown = name + ("|" if int(ui.now() * 2) % 2 == 0 else " ")
        ui.text(screen, ui.h2, shown if name else ("|" if int(ui.now() * 2) % 2 == 0 else ""),
                PAL["ink"], (box.x + 16, box.centery), "midleft", False)
        if not name:
            ui.text(screen, ui.body, "Type a name...", PAL["dim"], (box.x + 34, box.centery),
                    "midleft", False)
        ui.text(screen, ui.small, "Press ENTER to create the card", PAL["muted"],
                (left.x + 22, left.y + 124))
        ui.text(screen, ui.tiny, "Tip: the QR text is the player's name, so keep it short.",
                PAL["dim"], (left.x + 22, left.y + 154))
        ui.text(screen, ui.tiny, f"Saved in the '{QR_FOLDER}' folder next to this file.",
                PAL["dim"], (left.x + 22, left.y + 176))

        card = pygame.Rect(470, 96, 300, 380)
        ui.panel(screen, card, 24, fill=(250, 250, 255, 245), border=(255, 255, 255, 255))
        if qr_img:
            screen.blit(qr_img, (card.x + 25, card.y + 24))
            ui.text(screen, ui.h2, shown_name[:16], (30, 34, 66), (card.centerx, card.y + 304),
                    "center", False)
            ui.text(screen, ui.tiny, shown_path[-34:], (110, 116, 150), (card.centerx, card.y + 336),
                    "center", False)
        else:
            ui.text(screen, ui.body, "Your QR card", (110, 116, 150), (card.centerx, card.centery - 12),
                    "center", False)
            ui.text(screen, ui.body, "appears here", (110, 116, 150), (card.centerx, card.centery + 14),
                    "center", False)
        ui.hint_bar(screen, [("Enter", "Create"), ("Esc", "Back")])
        ui.draw_fade(screen)
        pygame.display.flip()
        clock.tick(60)


def leaderboard_screen(screen, clock, ui, players):
    ui.fade = 255
    medals = [(255, 208, 64), (204, 210, 226), (205, 127, 80)]
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise SystemExit
            if e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_RETURN):
                return
        ui.backdrop(screen)
        ui.text(screen, ui.h1, "LEADERBOARD", PAL["gold"], (SW // 2, 44), "center")
        card = pygame.Rect(130, 86, 540, 380)
        ui.panel(screen, card, 24, fill=(12, 14, 40, 195))
        ranked = sorted(players.items(), key=lambda kv: kv[1].get("best", 0), reverse=True)[:7]
        if not ranked:
            ui.text(screen, ui.h2, "No players yet", PAL["muted"], (card.centerx, card.centery - 14), "center")
            ui.text(screen, ui.small, "Register a player to get on the board.", PAL["dim"],
                    (card.centerx, card.centery + 20), "center", False)
        for i, (pname, p) in enumerate(ranked):
            r = pygame.Rect(card.x + 16, card.y + 16 + i * 51, card.w - 32, 44)
            ui.panel(screen, r, 14, fill=(255, 255, 255, 18 if i else 40), border=None, shadow=False)
            col = medals[i] if i < 3 else PAL["dim"]
            pygame.draw.circle(screen, col, (r.x + 26, r.centery), 15)
            ui.text(screen, ui.small, str(i + 1), (30, 26, 10) if i < 3 else PAL["ink"],
                    (r.x + 26, r.centery), "center", False)
            ui.text(screen, ui.h2, pname[:16], PAL["ink"], (r.x + 56, r.centery), "midleft", False)
            if p.get("sig"):
                ui.chip(screen, "FACE", PAL["blue"], (r.x + 290, r.centery), ui.tiny, dot=False)
            ui.text(screen, ui.num, f"{p.get('best', 0):05d}", PAL["gold"], (r.right - 18, r.centery),
                    "midright", False)
        ui.hint_bar(screen, [("Esc", "Back")])
        ui.draw_fade(screen)
        pygame.display.flip()
        clock.tick(60)


def register_screen(screen, clock, tracker, ui, players):
    """Step 1: scan the player's QR code.  Step 2: learn their face."""
    cam = PreviewCache((440, 330))
    rect = pygame.Rect(30, 96, 440, 330)
    stage, name, samples, last_fid, qr_only = "qr", None, [], -1, False
    tracker.clear_qr()
    tracker.scan_qr, tracker.want_sig, tracker.want_pose = True, False, False
    ui.fade = 255

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise SystemExit
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return
                if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and stage == "done":
                    return

        t = tracker.snapshot()

        if stage == "qr" and t["qr"]:
            name = t["qr"].strip()[:30]
            if name:
                stage = "face"
                tracker.scan_qr, tracker.want_sig, tracker.want_pose = False, True, True
            else:
                tracker.clear_qr()

        if stage == "face":
            if t["warning"]:                              # no MediaPipe: QR-only player
                players[name] = dict(sig=None, thr=0.0,
                                     best=players.get(name, {}).get("best", 0),
                                     registered=datetime.now().strftime("%Y-%m-%d %H:%M"))
                save_players(players)
                qr_only, stage = True, "done"
            elif t["sig"] is not None and t["frame_id"] != last_fid:
                if t["frame_id"] % 2 == 0:
                    samples.append(t["sig"])
                last_fid = t["frame_id"]
                if len(samples) >= FACE_SAMPLES:
                    arr = np.array(samples)
                    mean = arr.mean(axis=0)
                    dists = np.sqrt(((arr - mean) ** 2).mean(axis=1))
                    thr = max(float(np.percentile(dists, 95)) * FACE_TOLERANCE, 0.01)
                    players[name] = dict(
                        sig=mean.tolist(), thr=thr,
                        best=players.get(name, {}).get("best", 0),
                        registered=datetime.now().strftime("%Y-%m-%d %H:%M"))
                    save_players(players)
                    tracker.want_sig = False
                    stage = "done"

        ui.backdrop(screen)
        ui.text(screen, ui.h1, "REGISTER PLAYER", PAL["ink"], (30, 24))
        ui.text(screen, ui.small, "Two quick steps and you are ready to play.", PAL["muted"], (30, 66))
        if name:
            ui.chip(screen, name[:16], PAL["green"], (SW - 130, 44))
        ui.camera(screen, cam, t, rect, scanning=(stage == "qr"))

        under = (rect.centerx, rect.bottom + 34)
        if stage == "qr":
            hint = qr_hint(t)
            ui.chip(screen, hint or "Show your QR card to the camera",
                    PAL["gold"] if hint else PAL["blue"], under)
        elif stage == "face":
            ui.chip(screen, "Look at the camera, move your head a little", PAL["blue"], under)
            ui.bar(screen, (rect.x + 40, rect.bottom + 58, rect.w - 80, 10),
                   len(samples) / FACE_SAMPLES)
        else:
            ui.chip(screen, f"{name} is registered!" + ("  (QR only)" if qr_only else ""),
                    PAL["green"], under)

        side = pygame.Rect(490, 96, 280, 330)
        ui.panel(screen, side, 22, fill=(12, 14, 40, 190))
        steps = [("Scan your QR card", "Hold the card flat, 15-40 cm from the camera."),
                 ("Learn your face", "Look straight, then turn your head slowly."),
                 ("All set!", "Pick PLAY in the menu and jump in.")]
        cur = {"qr": 0, "face": 1, "done": 3}[stage]
        for i, (title, desc) in enumerate(steps):
            cy = side.y + 48 + i * 96
            cx = side.x + 38
            if i < 2:
                pygame.draw.line(screen, PAL["green"] if i < cur else PAL["dim"],
                                 (cx, cy + 20), (cx, cy + 76), 3)
            if i < cur:
                pygame.draw.circle(screen, PAL["green"], (cx, cy), 18)
                pygame.draw.lines(screen, (10, 40, 20), False,
                                  [(cx - 8, cy), (cx - 2, cy + 7), (cx + 9, cy - 7)], 4)
            elif i == cur:
                pulse = int(2 * math.sin(ui.now() * 6))
                pygame.draw.circle(screen, PAL["gold"], (cx, cy), 18 + pulse)
                ui.text(screen, ui.small, str(i + 1), (44, 30, 8), (cx, cy), "center", False)
            else:
                pygame.draw.circle(screen, PAL["dim"], (cx, cy), 18, 3)
                ui.text(screen, ui.small, str(i + 1), PAL["dim"], (cx, cy), "center", False)
            on = i <= cur
            ui.text(screen, ui.small, title, PAL["ink"] if on else PAL["dim"], (cx + 34, cy - 12), shadow=False)
            for j, line in enumerate(wrap_text(desc, 24)):
                ui.text(screen, ui.tiny, line, PAL["muted"] if on else PAL["dim"],
                        (cx + 34, cy + 10 + j * 16), shadow=False)
        if stage == "done":
            ui.hint_bar(screen, [("Enter", "Continue")])
        else:
            ui.hint_bar(screen, [("Esc", "Back")])
        ui.draw_fade(screen)
        pygame.display.flip()
        clock.tick(60)


def login_screen(screen, clock, tracker, ui, players):
    """Recognize the player by face (QR card also works)."""
    cam = PreviewCache((440, 330))
    rect = pygame.Rect(30, 96, 440, 330)
    tracker.clear_qr()
    tracker.scan_qr, tracker.want_sig, tracker.want_pose = True, True, True
    candidate, streak, last_fid = None, 0, -1
    status, tone = "Show your QR card or look at the camera", "blue"
    ui.fade = 255

    while True:
        names = list(players)[:8]
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise SystemExit
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return None
                if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    return "Guest"
                if pygame.K_1 <= e.key <= pygame.K_8 and e.key - pygame.K_1 < len(names):
                    pick = names[e.key - pygame.K_1]
                    flash_welcome(screen, clock, ui, pick, 20)
                    return pick

        t = tracker.snapshot()

        if t["qr"]:
            qr_name = t["qr"].strip()
            if qr_name in players:
                flash_welcome(screen, clock, ui, qr_name)
                return qr_name
            status, tone = f"'{qr_name[:18]}' is not registered yet", "red"
            tracker.clear_qr()

        if t["frame_id"] != last_fid and not t["error"]:
            last_fid = t["frame_id"]
            if t["sig"] is None:
                candidate, streak = None, 0
            elif not any(p.get("sig") for p in players.values()):
                status, tone = "No face registered yet - use your QR card", "blue"
            else:
                who, _closeness = match_player(t["sig"], players)
                if who is None:
                    candidate, streak = None, 0
                    status, tone = "Face not recognized - register first", "red"
                else:
                    streak = streak + 1 if who == candidate else 1
                    candidate = who
                    status, tone = f"Hello {who}!", "green"
                    if streak >= FACE_CONFIRM_FRAMES:
                        flash_welcome(screen, clock, ui, who)
                        return who

        ui.backdrop(screen)
        ui.text(screen, ui.h1, "WHO'S PLAYING?", PAL["ink"], (30, 24))
        ui.text(screen, ui.small, "Show your QR card, or let the camera recognize your face.",
                PAL["muted"], (30, 66))
        ui.camera(screen, cam, t, rect, scanning=True)

        hint = qr_hint(t)
        under = (rect.centerx, rect.bottom + 34)
        if hint:
            ui.chip(screen, hint, PAL["gold"], under)
        else:
            ui.chip(screen, status, PAL[tone], under)
        if candidate:
            ui.bar(screen, (rect.x + 40, rect.bottom + 58, rect.w - 80, 10),
                   streak / FACE_CONFIRM_FRAMES)
        if t["warning"]:
            ui.text(screen, ui.tiny, "Face tracking is off (MediaPipe missing) - QR login only.",
                    PAL["orange"], (SW - 30, 70), "topright", False)

        side = pygame.Rect(490, 96, 280, 330)
        ui.panel(screen, side, 22, fill=(12, 14, 40, 190))
        ui.text(screen, ui.small, "PLAYERS", PAL["gold"], (side.x + 18, side.y + 14))
        ui.text(screen, ui.tiny, "press a number to jump in", PAL["muted"], (side.x + 18, side.y + 36))
        if not names:
            ui.text(screen, ui.body, "No players yet", PAL["muted"], (side.centerx, side.centery - 8), "center")
            ui.text(screen, ui.tiny, "Register a player first", PAL["dim"], (side.centerx, side.centery + 18),
                    "center", False)
        for i, pname in enumerate(names):
            r = pygame.Rect(side.x + 12, side.y + 62 + i * 32, side.w - 24, 28)
            hot = pname == candidate
            ui.panel(screen, r, 10, fill=(*PAL["green"], 70) if hot else (255, 255, 255, 16),
                     border=(*PAL["green"], 220) if hot else None, shadow=False)
            ui.keycap(screen, str(i + 1), r.x + 6, r.y + 3)
            ui.text(screen, ui.small, pname[:14], PAL["ink"], (r.x + 42, r.centery), "midleft", False)
            ui.text(screen, ui.tiny, f"{players[pname].get('best', 0):05d}", PAL["muted"],
                    (r.right - 10, r.centery), "midright", False)
        ui.hint_bar(screen, [("1-8", "Quick pick"), ("Enter", "Guest"), ("Esc", "Back")])
        ui.draw_fade(screen)
        pygame.display.flip()
        clock.tick(60)


# ------------------------------------------------------------------ in-game HUD
HELP_ROWS = (
    ("MOVE", PAL["blue"], "Tilt head", "Palm left / right"),
    ("JUMP", PAL["green"], "Open mouth", "Pinch fingers"),
    ("SPRINT", PAL["orange"], "Raise brows", "Peace sign"),
    ("FIRE", PAL["red"], "Wink", "Point finger"),
    ("STOP", PAL["dim"], "-", "Closed fist"),
)


def draw_hud(ui, screen, name, score, best, coins_got, lives, elapsed, progress):
    top = pygame.Rect(10, 10, 570, 50)
    ui.panel(screen, top, 16, fill=(10, 12, 34, 185), border=(255, 255, 255, 45))
    ui.avatar(screen, name, (38, 35), 18)
    ui.text(screen, ui.small, name[:12], PAL["ink"], (64, 12))
    ui.text(screen, ui.tiny, f"BEST {best:05d}", PAL["muted"], (64, 32))
    ui.text(screen, ui.tiny, "SCORE", PAL["muted"], (196, 12))
    ui.text(screen, ui.num, f"{score:05d}", PAL["gold"], (196, 26))
    ui.coin_icon(screen, 320, 35)
    ui.text(screen, ui.num, f"x{coins_got}", PAL["ink"], (336, 24))
    for i in range(3):
        ui.heart(screen, 410 + i * 28, 33, 20, PAL["red"] if i < lives else (60, 40, 60))
    ui.text(screen, ui.tiny, "TIME", PAL["muted"], (508, 12))
    ui.text(screen, ui.num, f"{int(elapsed)}", PAL["ink"], (508, 26))

    track = pygame.Rect(10, 68, 570, 8)                      # level progress
    ui.panel(screen, track, 4, fill=(0, 0, 0, 120), border=None, shadow=False)
    fw = int(track.w * progress)
    if fw > 8:
        pygame.draw.rect(screen, PAL["gold"], (track.x, track.y, fw, track.h), border_radius=4)
    pygame.draw.polygon(screen, PAL["green"], [(track.right - 2, track.y - 8), (track.right - 2, track.y + 2),
                                               (track.right + 10, track.y - 3)])
    pygame.draw.circle(screen, PAL["red"], (track.x + fw, track.centery), 7)
    pygame.draw.circle(screen, (255, 255, 255), (track.x + fw, track.centery), 7, 2)


def draw_help(ui, screen):
    card = pygame.Rect(10, 90, 424, 186)
    ui.panel(screen, card, 18, fill=(10, 12, 34, 205), border=(255, 255, 255, 50))
    ui.text(screen, ui.small, "CONTROLS", PAL["gold"], (card.x + 16, card.y + 10))
    ui.text(screen, ui.tiny, "FACE", PAL["muted"], (card.x + 124, card.y + 13))
    ui.text(screen, ui.tiny, "FINGERS", PAL["muted"], (card.x + 270, card.y + 13))
    ui.keycap(screen, "H", card.right - 40, card.y + 8)
    for i, (label, col, face, finger) in enumerate(HELP_ROWS):
        y = card.y + 38 + i * 28
        pill = pygame.Rect(card.x + 14, y, 86, 22)
        pygame.draw.rect(screen, col, pill, border_radius=11)
        ui.text(screen, ui.tiny, label, (20, 20, 30), pill.center, "center", False)
        ui.text(screen, ui.small, face, PAL["ink"], (card.x + 124, y + 11), "midleft", False)
        ui.text(screen, ui.small, finger, PAL["ink"], (card.x + 270, y + 11), "midleft", False)
    ui.text(screen, ui.tiny, "Keyboard: arrows - Space - Shift - F", PAL["muted"],
            (card.x + 16, card.bottom - 18), shadow=False)


def draw_actions(ui, screen, inp):
    bar = pygame.Rect(SW // 2 - 200, SH - 50, 400, 40)
    ui.panel(screen, bar, 20, fill=(8, 10, 30, 190), border=(255, 255, 255, 45))
    x = bar.x + 12
    specs = (("MOVE", 108, PAL["blue"], inp["left"] or inp["right"]),
             ("JUMP", 76, PAL["green"], inp["jump"]),
             ("SPRINT", 92, PAL["orange"], inp["sprint"]),
             ("FIRE", 70, PAL["red"], inp["fire"]))
    for label, w, col, lit in specs:
        r = pygame.Rect(x, bar.y + 6, w, 28)
        pygame.draw.rect(screen, col if lit else (40, 44, 80), r, border_radius=14)
        fg = (20, 20, 30) if lit else PAL["muted"]
        if label == "MOVE":
            for sign, on in ((-1, inp["left"]), (1, inp["right"])):
                ax = r.x + 14 if sign < 0 else r.right - 14
                pts = [(ax + sign * -5, r.centery - 6), (ax + sign * -5, r.centery + 6),
                       (ax + sign * 5, r.centery)]
                pygame.draw.polygon(screen, (255, 255, 255) if on else fg, pts)
            ui.text(screen, ui.tiny, label, fg, r.center, "center", False)
        else:
            ui.text(screen, ui.tiny, label, fg, r.center, "center", False)
        x += w + 8


def draw_end_card(ui, screen, state, score, best, elapsed, coins_got, new_best):
    veil = pygame.Surface((SW, SH), pygame.SRCALPHA)
    veil.fill((0, 0, 0, 150))
    screen.blit(veil, (0, 0))
    card = pygame.Rect(SW // 2 - 240, 110, 480, 330)
    win = state == "win"
    accent = PAL["gold"] if win else PAL["red"]
    ui.panel(screen, card, 28, fill=(12, 14, 40, 245), border=(*accent, 230))
    ui.outline_text(screen, ui.title, "YOU WIN!" if win else "GAME OVER", accent,
                    (60, 20, 20), (card.centerx, card.y + 62), w=3)
    if new_best:
        ui.chip(screen, "NEW BEST SCORE!", PAL["green"], (card.centerx, card.y + 118))
    stats = (("SCORE", f"{score:05d}", PAL["gold"]), ("BEST", f"{max(best, score):05d}", PAL["ink"]),
             ("TIME", f"{int(elapsed)}s", PAL["ink"]), ("COINS", f"{coins_got}", PAL["ink"]))
    for i, (label, value, col) in enumerate(stats):
        r = pygame.Rect(card.x + 24 + i * 108, card.y + 150, 100, 70)
        ui.panel(screen, r, 14, fill=(255, 255, 255, 20), border=None, shadow=False)
        ui.text(screen, ui.tiny, label, PAL["muted"], (r.centerx, r.y + 14), "center", False)
        ui.text(screen, ui.num, value, col, (r.centerx, r.y + 44), "center", False)
    kx = card.x + 80
    kx += ui.keycap(screen, "R", kx, card.y + 262) + 8
    kx += ui.text(screen, ui.small, "Play again", PAL["ink"], (kx, card.y + 262), shadow=False).w + 30
    kx += ui.keycap(screen, "Esc", kx, card.y + 262) + 8
    ui.text(screen, ui.small, "Menu", PAL["ink"], (kx, card.y + 262), shadow=False)


def play_level(screen, clock, tracker, ui, name, players):
    tiles = ui.tiles
    grid, coin_tiles, goomba_tiles = build_level()
    coins = [pygame.Rect(x * T + 10, y * T + 10, 20, 20) for x, y in coin_tiles]
    enemies = [Body(x * T + 2, 11 * T + 4, 36, 36) for x in goomba_tiles]
    for g in enemies:
        g.vx = -1.2
    player = Body(2 * T, 10 * T, 30, 38)
    fireballs = []

    score, lives, coins_got = 0, 3, 0
    best = players.get(name, {}).get("best", 0)
    new_best = False
    facing, invuln, buffer, coyote, fire_cd = 1, 0, 0, 0, 0
    prev_jump, on_ground = False, False
    state, popups, show_cam = "play", [], True
    start, end_time = time.time(), 0
    help_until = start + 15
    cam_cache = PreviewCache((200, 150), 14)
    clouds = [(i * 330 + 80, 60 + (i * 47) % 90) for i in range(12)]
    inp = dict(left=False, right=False, jump=False, sprint=False, fire=False)
    ui.fade = 255

    def finish(new_state, bonus=0):
        nonlocal state, end_time, score, best, new_best
        state, end_time = new_state, time.time() - start
        score += bonus
        if name in players and score > players[name].get("best", 0):
            players[name]["best"] = best = score
            new_best = True
            save_players(players)

    def respawn():
        cp = max(c for c in CHECKPOINTS if c * T <= player.x)
        player.x, player.y, player.vx, player.vy = cp * T, 2 * T, 0.0, 0.0

    def hurt():
        nonlocal lives, invuln
        lives -= 1
        if lives <= 0:
            finish("gameover")
        else:
            respawn()
            invuln = 120

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise SystemExit
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return "quit"
                if e.key == pygame.K_c:
                    show_cam = not show_cam
                if e.key == pygame.K_r:
                    return "restart"
                if e.key == pygame.K_h:
                    help_until = 0 if time.time() < help_until else time.time() + 15

        t = tracker.snapshot()
        keys = pygame.key.get_pressed()

        if state == "play":
            kdir = int(keys[pygame.K_RIGHT] or keys[pygame.K_d]) - \
                   int(keys[pygame.K_LEFT] or keys[pygame.K_a])
            direction = kdir if kdir else t["move"]
            jump_in = bool(keys[pygame.K_SPACE] or keys[pygame.K_UP] or
                           keys[pygame.K_w] or t["jump"])
            sprint_in = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] or t["sprint"])
            fire_in = bool(keys[pygame.K_f] or t["fire"])
            inp = dict(left=direction < 0, right=direction > 0, jump=jump_in,
                       sprint=sprint_in, fire=fire_in)
            top_speed = MAX_SPEED * (SPRINT_MULT if sprint_in else 1.0)

            if direction:
                player.vx = max(-top_speed, min(top_speed, player.vx + direction * ACCEL))
                facing = direction
            elif abs(player.vx) <= FRICTION:
                player.vx = 0.0
            else:
                player.vx -= FRICTION if player.vx > 0 else -FRICTION

            # jump buffer + coyote time make face / finger control forgiving
            if jump_in and not prev_jump:
                buffer = 6
            prev_jump = jump_in
            coyote = 6 if on_ground else coyote - 1
            if buffer > 0 and coyote > 0:
                player.vy, buffer, coyote = JUMP_V, 0, 0
            buffer = max(0, buffer - 1)
            if not jump_in and player.vy < -5:
                player.vy = -5.0
            player.vy = min(player.vy + GRAVITY, MAX_FALL)

            on_ground, hit, bumped = move_body(player, grid)
            if hit:
                player.vx = 0.0
            for tx, ty in bumped:
                if grid[ty][tx] == "?":
                    grid[ty][tx] = "U"
                    score += 100
                    coins_got += 1
                    popups.append([tx * T + 8, ty * T - 10, 40])

            fire_cd = max(0, fire_cd - 1)
            if fire_in and fire_cd == 0:
                fb = Body(player.x + (player.w if facing > 0 else -12), player.y + 12, 12, 12)
                fb.vx, fb.vy, fb.life = 9.0 * facing, -2.0, 100
                fireballs.append(fb)
                fire_cd = 18
            for fb in fireballs[:]:
                fb.vy = min(fb.vy + GRAVITY * 0.8, MAX_FALL)
                f_ground, f_wall, _ = move_body(fb, grid)
                if f_ground:
                    fb.vy = -6.0
                fb.life -= 1
                dead = f_wall or fb.life <= 0 or fb.y > ROWS * T
                for g in enemies[:]:
                    if fb.rect.colliderect(g.rect):
                        enemies.remove(g)
                        score += 100
                        popups.append([g.x, g.y - 10, 40])
                        dead = True
                        break
                if dead:
                    fireballs.remove(fb)

            pr = player.rect
            for c in coins[:]:
                if pr.colliderect(c):
                    coins.remove(c)
                    score += 50
                    coins_got += 1

            for g in enemies[:]:
                if abs(g.x - player.x) > SW:
                    continue
                g.vy = min(g.vy + GRAVITY, MAX_FALL)
                _, wall, _ = move_body(g, grid)
                if wall:
                    g.vx = -g.vx
                if g.y > ROWS * T + 50:
                    enemies.remove(g)
                    continue
                if pr.colliderect(g.rect):
                    if player.vy > 0 and (player.y + player.h) - g.y < 24:
                        enemies.remove(g)
                        player.vy = STOMP_V
                        score += 100
                        popups.append([g.x, g.y - 10, 40])
                    elif invuln == 0:
                        hurt()
                        break

            if state == "play":
                if invuln > 0:
                    invuln -= 1
                if player.y > ROWS * T + 60:
                    hurt()
                for ty in range(int(player.y // T), int((player.y + player.h - 1) // T) + 1):
                    for tx in range(int(player.x // T), int((player.x + player.w - 1) // T) + 1):
                        if state == "play" and 0 <= tx < W and 0 <= ty < ROWS \
                                and grid[ty][tx] == "F":
                            finish("win", 1000)

        # ----------------------------------------------------------- draw world
        cam = max(0, min(player.x - 300, W * T - SW))
        screen.fill((92, 148, 252))
        for cx, cy in clouds:
            x = int(cx - cam * 0.5) % (SW + 300) - 150
            pygame.draw.ellipse(screen, (255, 255, 255), (x, cy, 110, 36))
            pygame.draw.ellipse(screen, (255, 255, 255), (x + 25, cy - 16, 60, 36))

        for ty in range(ROWS):
            for tx in range(int(cam // T), int((cam + SW) // T) + 2):
                if tx >= W:
                    break
                ch = grid[ty][tx]
                if ch in tiles:
                    screen.blit(tiles[ch], (tx * T - cam, ty * T))
                elif ch == "F":
                    x = tx * T - cam
                    pygame.draw.rect(screen, (230, 230, 230), (x + 17, ty * T, 6, T))
                    if ty == 2:
                        pygame.draw.circle(screen, (255, 220, 60), (x + 20, ty * T), 8)
                        pygame.draw.polygon(screen, (40, 200, 80),
                                            [(x + 17, ty * T + 4), (x - 22, ty * T + 20),
                                             (x + 17, ty * T + 36)])

        for c in coins:
            if -T < c.x - cam < SW:
                pygame.draw.ellipse(screen, (255, 210, 30), (c.x - cam, c.y, 20, 20))
                pygame.draw.ellipse(screen, (200, 150, 0), (c.x - cam + 6, c.y + 3, 8, 14), 2)
        for g in enemies:
            if -T < g.x - cam < SW:
                draw_goomba(screen, g.rect.move(-int(cam), 0))
        for fb in fireballs:
            pos = (int(fb.x - cam + 6), int(fb.y + 6))
            pygame.draw.circle(screen, (255, 120, 20), pos, 7)
            pygame.draw.circle(screen, (255, 230, 80), pos, 3)
        draw_player(screen, player.rect.move(-int(cam), 0), facing,
                    invuln > 0 and (invuln // 5) % 2 == 0)

        for p in popups[:]:
            p[1] -= 1
            p[2] -= 1
            if p[2] <= 0:
                popups.remove(p)
            else:
                img = ui.small.render("+100", True, PAL["gold"])
                img.set_alpha(min(255, p[2] * 9))
                screen.blit(img, (p[0] - cam, p[1]))

        # ------------------------------------------------------------- draw HUD
        elapsed = end_time if state != "play" else time.time() - start
        draw_hud(ui, screen, name, score, max(best, score), coins_got, lives, elapsed,
                 max(0.0, min(1.0, player.x / ((W - 6) * T))))

        if time.time() < help_until and state == "play":
            draw_help(ui, screen)

        if show_cam:
            frame = pygame.Rect(SW - 210, 10, 200, 150)
            ui.panel(screen, frame.inflate(8, 8), 18, fill=(8, 10, 30, 200), border=(255, 255, 255, 70))
            surf = cam_cache.get(t)
            if surf:
                screen.blit(surf, frame)
                info = pygame.Rect(SW - 210, 168, 200, 46)
                ui.panel(screen, info, 12, fill=(10, 12, 34, 185), border=(255, 255, 255, 40))
                for i, (label, value, col) in enumerate((("HAND", t["hand_g"], PAL["green"]),
                                                         ("FACE", t["face_g"], PAL["blue"]))):
                    ui.text(screen, ui.tiny, label, col, (info.x + 10, info.y + 6 + i * 18), shadow=False)
                    ui.text(screen, ui.tiny, value[:20], PAL["ink"], (info.x + 56, info.y + 6 + i * 18),
                            shadow=False)
            else:
                pygame.draw.rect(screen, (26, 30, 64), frame, border_radius=14)
                msg = "Camera off - keyboard only" if t["error"] else "Starting camera..."
                ui.text(screen, ui.tiny, msg, PAL["muted"], frame.center, "center", False)

        draw_actions(ui, screen, inp)

        if state != "play":
            draw_end_card(ui, screen, state, score, best, elapsed, coins_got, new_best)

        ui.draw_fade(screen)
        pygame.display.flip()
        clock.tick(60)


# ----------------------------------------------------------------- app runner
def run_app():
    pygame.init()
    screen = pygame.display.set_mode((SW, SH))
    pygame.display.set_caption("AR Super Mario - face + hand + QR")
    clock = pygame.time.Clock()
    ui = UI()
    players = load_players()
    tracker, started = Tracker(), False

    try:
        while True:
            tracker.scan_qr = tracker.want_sig = tracker.want_pose = False   # idle in menus
            choice = main_menu(screen, clock, ui, players)
            if choice == "quit":
                break
            if choice == "qr":
                qr_screen(screen, clock, ui, players)
            elif choice == "board":
                leaderboard_screen(screen, clock, ui, players)
            else:
                if not started:
                    tracker.start()                      # camera only starts when needed
                    started = True
                if choice == "register":
                    register_screen(screen, clock, tracker, ui, players)
                else:
                    name = login_screen(screen, clock, tracker, ui, players)
                    if name is not None:
                        tracker.scan_qr = tracker.want_sig = False
                        tracker.want_pose = True
                        while play_level(screen, clock, tracker, ui, name, players) == "restart":
                            pass
    except SystemExit:
        pass
    finally:
        tracker.stop()
        pygame.quit()


def main():
    if mp_solutions is None:
        print("NOTE: MediaPipe 'solutions' not available -> hand/face tracking disabled.")
        print("      Fix:  pip install mediapipe==0.10.14   (camera + QR still work)")
    run_app()


if __name__ == "__main__":
    main()