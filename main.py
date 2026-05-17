"""
Flappy Bird — Hand Gesture Edition
Controls: hold your open hand in front of the camera — the bird follows your wrist height.
"""

import sys
import time
import math
import random
import ctypes
from typing import Optional

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    print("MediaPipe not found. Install with:  pip install mediapipe>=0.10.0")
    sys.exit(1)

# ─── Tuneable constants ────────────────────────────────────────────────────────
GRAVITY: float = 0.4
FLAP_STRENGTH: float = -5.5
PIPE_SPEED: int = 3
PIPE_GAP: int = 160
PIPE_INTERVAL: int = 90           # frames between pipe spawns
WRIST_VELOCITY_THRESHOLD: int = 15  # px of upward wrist movement to trigger flap

GAME_W, GAME_H = 400, 600
CAM_W,  CAM_H  = 400, 600

# Colours (BGR)
SKY_TOP    = (235, 200, 100)
SKY_BTN    = (255, 230, 160)
BIRD_COL   = (0, 220, 255)
BEAK_COL   = (0, 140, 255)
PIPE_COL   = (34, 139, 34)
PIPE_EDGE  = (0,  90,  0)
GROUND_COL = (60, 160, 60)
TEXT_COL   = (255, 255, 255)
SHADOW_COL = (30,  30,  30)

WINDOW_NAME = "Flappy Bird — Hand Gesture"


# ─── Screen resolution helper (Windows) ───────────────────────────────────────
def _get_screen_size() -> tuple[int, int]:
    try:
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


# ─── Game state enum ──────────────────────────────────────────────────────────
class State:
    MENU     = "MENU"
    PLAYING  = "PLAYING"
    GAMEOVER = "GAMEOVER"


# ─── Hand gesture detector ────────────────────────────────────────────────────
class HandGestureDetector:
    def __init__(self) -> None:
        self.mp_hands = mp.solutions.hands
        self.mp_draw  = mp.solutions.drawing_utils
        self.mp_style = mp.solutions.drawing_styles
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self._prev_wrist_y: Optional[float] = None
        self.last_hand_time: float = time.time()

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        """
        Run MediaPipe on *frame* (BGR, CAM_W×CAM_H).
        Returns (annotated_frame, flap_detected).
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        annotated = frame.copy()
        flap = False

        if results.multi_hand_landmarks:
            self.last_hand_time = time.time()
            hand_lm = results.multi_hand_landmarks[0]

            self.mp_draw.draw_landmarks(
                annotated, hand_lm,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_style.get_default_hand_landmarks_style(),
                self.mp_style.get_default_hand_connections_style(),
            )

            wrist_y_px = hand_lm.landmark[0].y * CAM_H  # normalised → pixels
            if self._prev_wrist_y is not None:
                # Positive delta = wrist moved upward (y decreases toward top)
                delta = self._prev_wrist_y - wrist_y_px
                if delta > WRIST_VELOCITY_THRESHOLD:
                    flap = True
            self._prev_wrist_y = wrist_y_px
        else:
            self._prev_wrist_y = None

        return annotated, flap


# ─── Pipe data ────────────────────────────────────────────────────────────────
class Pipe:
    def __init__(self, x: float, gap_top: int) -> None:
        self.x = x
        self.gap_top = gap_top
        self.scored = False

    @property
    def gap_bottom(self) -> int:
        return self.gap_top + PIPE_GAP

    def rects(self, w: int = 52) -> tuple[tuple, tuple]:
        top    = (int(self.x), 0,              w, self.gap_top)
        bottom = (int(self.x), self.gap_bottom, w, GAME_H - self.gap_bottom)
        return top, bottom


# ─── Flappy Bird game ─────────────────────────────────────────────────────────
class FlappyBirdGame:
    GROUND_H = 40
    PIPE_W   = 52
    BIRD_R   = 16

    def __init__(self, width: int = GAME_W, height: int = GAME_H) -> None:
        self.w = width
        self.h = height
        self.state = State.MENU
        self.reset()

    def reset(self) -> None:
        self.bird_x      = self.w // 4
        self.bird_y      = float(self.h // 2)
        self.bird_vy     = 0.0
        self.pipes: list[Pipe] = []
        self.frame_count = 0
        self.score       = 0
        self._flap_flash = 0

    def update(self, flap: bool) -> bool:
        if self.state != State.PLAYING:
            return False

        self.frame_count += 1

        if flap:
            self.bird_vy = FLAP_STRENGTH
            self._flap_flash = 12

        self.bird_vy += GRAVITY
        self.bird_y  += self.bird_vy

        if self._flap_flash > 0:
            self._flap_flash -= 1

        if self.frame_count % PIPE_INTERVAL == 0:
            min_top = 60
            max_top = self.h - self.GROUND_H - PIPE_GAP - 60
            gap_top = random.randint(min_top, max_top)
            self.pipes.append(Pipe(x=float(self.w), gap_top=gap_top))

        for pipe in self.pipes:
            pipe.x -= PIPE_SPEED
            if not pipe.scored and pipe.x + self.PIPE_W < self.bird_x:
                pipe.scored = True
                self.score += 1

        self.pipes = [p for p in self.pipes if p.x + self.PIPE_W > 0]

        if self._check_collision():
            self.state = State.GAMEOVER
            return True
        return False

    def _check_collision(self) -> bool:
        bx, by, br = self.bird_x, int(self.bird_y), self.BIRD_R

        if by - br < 0 or by + br >= self.h - self.GROUND_H:
            return True

        shrink = 4
        for pipe in self.pipes:
            top_r, bot_r = pipe.rects(self.PIPE_W)
            for rx, ry, rw, rh in (top_r, bot_r):
                closest_x = max(rx + shrink, min(bx, rx + rw - shrink))
                closest_y = max(ry + shrink, min(by, ry + rh - shrink))
                dx, dy = bx - closest_x, by - closest_y
                if dx * dx + dy * dy < (br - shrink) ** 2:
                    return True
        return False

    # ── Rendering ─────────────────────────────────────────────────────────────
    def render(self) -> np.ndarray:
        canvas = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self._draw_background(canvas)
        self._draw_pipes(canvas)
        self._draw_bird(canvas)
        self._draw_ground(canvas)
        self._draw_ui(canvas)
        return canvas

    def _draw_background(self, canvas: np.ndarray) -> None:
        band = self.h // 6
        for i in range(6):
            t = i / 5.0
            b = int(SKY_TOP[0] * (1 - t) + SKY_BTN[0] * t)
            g = int(SKY_TOP[1] * (1 - t) + SKY_BTN[1] * t)
            r = int(SKY_TOP[2] * (1 - t) + SKY_BTN[2] * t)
            canvas[i * band: (i + 1) * band, :] = (b, g, r)

    def _draw_pipes(self, canvas: np.ndarray) -> None:
        for pipe in self.pipes:
            top_r, bot_r = pipe.rects(self.PIPE_W)
            for rx, ry, rw, rh in (top_r, bot_r):
                cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), PIPE_COL, -1)
                cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), PIPE_EDGE, 2)
                cap_h = 14
                cy = (ry + rh - cap_h) if ry == 0 else ry
                cv2.rectangle(canvas, (rx - 4, cy), (rx + rw + 4, cy + cap_h), PIPE_COL, -1)
                cv2.rectangle(canvas, (rx - 4, cy), (rx + rw + 4, cy + cap_h), PIPE_EDGE, 2)

    def _draw_bird(self, canvas: np.ndarray) -> None:
        bx, by = self.bird_x, int(self.bird_y)
        r = self.BIRD_R
        angle = max(-30, min(30, int(self.bird_vy * 3)))

        cv2.circle(canvas, (bx, by), r, BIRD_COL, -1)
        cv2.circle(canvas, (bx, by), r, (0, 180, 220), 2)

        ex, ey = bx + 6, by - 4
        cv2.circle(canvas, (ex, ey), 4, (255, 255, 255), -1)
        cv2.circle(canvas, (ex + 1, ey), 2, (0, 0, 0), -1)

        rad = math.radians(-angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)

        def rot(px, py):
            return (int(bx + cos_a * px - sin_a * py),
                    int(by + sin_a * px + cos_a * py))

        beak = np.array([rot(r, -3), rot(r + 8, 0), rot(r, 3)], np.int32)
        cv2.fillPoly(canvas, [beak], BEAK_COL)
        cv2.ellipse(canvas, (bx - 2, by + 6), (8, 5), angle, 0, 360, (0, 180, 200), -1)

    def _draw_ground(self, canvas: np.ndarray) -> None:
        gy = self.h - self.GROUND_H
        cv2.rectangle(canvas, (0, gy), (self.w, self.h), GROUND_COL, -1)
        cv2.rectangle(canvas, (0, gy), (self.w, gy + 3), (40, 120, 40), -1)

    def _draw_ui(self, canvas: np.ndarray) -> None:
        if self.state == State.MENU:
            self._centered_text(canvas, "FLAPPY BIRD", self.h // 2 - 70, 1.4, 3)
            self._centered_text(canvas, "Show your open hand", self.h // 2, 0.6, 1)
            self._centered_text(canvas, "Raise it quickly to flap!", self.h // 2 + 38, 0.55, 1)

        elif self.state == State.PLAYING:
            score_str = str(self.score)
            (tw, _), _ = cv2.getTextSize(score_str, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
            cv2.putText(canvas, score_str, (self.w // 2 - tw // 2, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, SHADOW_COL, 4)
            cv2.putText(canvas, score_str, (self.w // 2 - tw // 2, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, TEXT_COL, 3)
            if self._flap_flash > 0:
                self._centered_text(canvas, "FLAP!", self.h // 2 - 80, 1.0, 2,
                                    colour=(0, 255, 255))

        elif self.state == State.GAMEOVER:
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, 0), (self.w, self.h), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)
            self._centered_text(canvas, "GAME OVER", self.h // 2 - 70, 1.2, 3,
                                 colour=(0, 60, 255))
            self._centered_text(canvas, f"Score: {self.score}", self.h // 2, 0.8, 2)
            self._centered_text(canvas, "Raise hand to restart", self.h // 2 + 50, 0.55, 1)

    @staticmethod
    def _centered_text(canvas, text, y, scale, thickness, colour=TEXT_COL) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
        x = (canvas.shape[1] - tw) // 2
        cv2.putText(canvas, text, (x + 1, y + 1), font, scale, SHADOW_COL, thickness + 1)
        cv2.putText(canvas, text, (x, y), font, scale, colour, thickness)


# ─── Letterbox helper — scale combined frame to fill screen ──────────────────
def _letterbox(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Fit *frame* inside target_w×target_h with black bars, no distortion."""
    fh, fw = frame.shape[:2]
    scale = min(target_w / fw, target_h / fh)
    nw, nh = int(fw * scale), int(fh * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y0 = (target_h - nh) // 2
    x0 = (target_w - nw) // 2
    out[y0: y0 + nh, x0: x0 + nw] = resized
    return out


# ─── Main loop ────────────────────────────────────────────────────────────────
def main() -> None:
    # ── Webcam init ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Connect a camera and try again.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)

    # ── MediaPipe init ───────────────────────────────────────────────────────
    try:
        detector = HandGestureDetector()
    except Exception as exc:
        print(f"ERROR: Could not initialise MediaPipe: {exc}")
        print("Install with:  pip install mediapipe>=0.10.0")
        sys.exit(1)

    game = FlappyBirdGame(GAME_W, GAME_H)

    # ── Fullscreen window setup ──────────────────────────────────────────────
    screen_w, screen_h = _get_screen_size()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # FPS tracking
    fps_timer = time.time()
    fps_frame_count = 0
    display_fps = 0.0

    print("=" * 55)
    print("  Flappy Bird — Hand Gesture Edition")
    print("  Hold your open hand up — move it up/down to fly.")
    print("  Press Q or Esc to quit.")
    print("=" * 55)

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            print("WARNING: Failed to read frame — skipping.")
            continue

        raw_frame = cv2.flip(raw_frame, 1)
        cam_frame = cv2.resize(raw_frame, (CAM_W, CAM_H))

        # ── Gesture detection ────────────────────────────────────────────────
        annotated_cam, flap_detected = detector.process(cam_frame)

        # ── "Show your hand!" warning ────────────────────────────────────────
        no_hand_secs = time.time() - detector.last_hand_time
        if no_hand_secs > 2.0:
            cv2.putText(annotated_cam, "Show your hand!", (10, CAM_H - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)

        if flap_detected:
            cv2.putText(annotated_cam, "FLAP!", (10, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)

        # ── Game state machine ───────────────────────────────────────────────
        if game.state == State.MENU:
            if flap_detected:
                game.reset()
                game.state = State.PLAYING
        elif game.state == State.PLAYING:
            game.update(flap_detected)
        elif game.state == State.GAMEOVER:
            if flap_detected:
                game.reset()
                game.state = State.PLAYING

        # ── Render ──────────────────────────────────────────────────────────
        game_canvas = game.render()

        fps_frame_count += 1
        elapsed = time.time() - fps_timer
        if elapsed >= 0.5:
            display_fps = fps_frame_count / elapsed
            fps_frame_count = 0
            fps_timer = time.time()

        cv2.putText(annotated_cam, f"FPS: {display_fps:.0f}", (CAM_W - 90, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 255, 200), 2)

        # ── Combine panels & letterbox to fullscreen ─────────────────────────
        combined = np.hstack([game_canvas, annotated_cam])
        display  = _letterbox(combined, screen_w, screen_h)

        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
