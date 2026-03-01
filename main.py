import cv2
import numpy as np
import random
import time
import os
import subprocess


class DoomscrollDetector:
    def __init__(self):
        # face landmark detection
        try:
            import dlib

            self.use_dlib = True
            self.detector = dlib.get_frontal_face_detector()
            self.predictor = dlib.shape_predictor(
                "shape_predictor_68_face_landmarks.dat"
            )
            print("Using dlib for face tracking")
        except Exception:
            self.use_dlib = False
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.eye_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_eye.xml"
            )
            print("Using OpenCV Haar Cascades for face tracking")

        self.roasts = [
            "You'll fail if you don't stop!",
            "Your dreams called - they want your attention back!",
            "Scrolling won't make that deadline disappear!",
            "The phone can wait. Your future can't.",
            "Success doesn't scroll itself into existence!",
            "That screen won't study for you!",
            "Your goals > Your feed. Remember that.",
            "Future you is watching. They're disappointed.",
            "Every scroll is a step backward. Look up!",
            "The algorithm wins again. Pathetic.",
            "Is this really more important than your goals?",
            "Your productivity just left the chat.",
            "Doomscrolling detected! You're better than this!",
            "PUT. THE. PHONE. DOWN. NOW.",
            "This is why you're behind schedule.",
        ]

        self.last_roast_time = 0.0
        self.roast_cooldown = 3.0
        self.current_roast = ""

        # --- Video overlay (inside OpenCV window) ---
        self.rickroll_video_path = (
            "/Users/afridee/pythonProjects/Doomscrolling_Blocker/rickroll.mp4"
        )
        self.video_cap = None
        self.video_fps = 30.0
        self.video_last_frame_time = 0.0
        self.video_frame = None  # cached last frame for smoother rendering
        self.overlay_alpha = 0.55

        # --- Audio (macOS afplay) ---
        # Create this file from the mp4 (see instructions above).
        self.rickroll_audio_path = (
            "/Users/afridee/pythonProjects/Doomscrolling_Blocker/rickroll.mp3"
        )
        self.audio_process = None
        self.last_audio_action = 0.0
        self.audio_action_cooldown_sec = 1.5  # avoid rapid start/stop spam

        # --- Smoothing / hysteresis ---
        self.doom_ema = 0.0
        self.ema_alpha = 0.20

        self.start_threshold = 0.70
        self.stop_threshold = 0.40

        self.start_hold_sec = 0.6
        self.stop_hold_sec = 1.0

        self.is_doom_mode = False
        self.doom_candidate_since = None
        self.normal_candidate_since = None

    # ---------------- Detection ----------------

    def detect_doomscroll_dlib(self, frame, gray) -> bool:
        faces = self.detector(gray)
        for face in faces:
            landmarks = self.predictor(gray, face)

            nose_tip = (landmarks.part(30).x, landmarks.part(30).y)
            chin = (landmarks.part(8).x, landmarks.part(8).y)
            forehead_approx = (landmarks.part(27).x, landmarks.part(27).y)

            left_eye_points = [
                (landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)
            ]
            right_eye_points = [
                (landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)
            ]

            left_eye_top = (left_eye_points[1][1] + left_eye_points[2][1]) / 2
            left_eye_bottom = (left_eye_points[4][1] + left_eye_points[5][1]) / 2
            left_eye_center = (left_eye_points[0][1] + left_eye_points[3][1]) / 2

            right_eye_top = (right_eye_points[1][1] + right_eye_points[2][1]) / 2
            right_eye_bottom = (right_eye_points[4][1] + right_eye_points[5][1]) / 2
            right_eye_center = (right_eye_points[0][1] + right_eye_points[3][1]) / 2

            left_ratio = abs(left_eye_center - left_eye_top) / (
                abs(left_eye_bottom - left_eye_top) + 1e-6
            )
            right_ratio = abs(right_eye_center - right_eye_top) / (
                abs(right_eye_bottom - right_eye_top) + 1e-6
            )
            eye_ratio = (left_ratio + right_ratio) / 2

            head_tilt = (chin[1] - nose_tip[1]) / (
                nose_tip[1] - forehead_approx[1] + 1e-6
            )

            return head_tilt > 1.3 or eye_ratio < 0.35

        return False

    def detect_doomscroll_opencv(self, frame, gray) -> bool:
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

            roi_gray = gray[y : y + int(h * 0.6), x : x + w]
            roi_color = frame[y : y + int(h * 0.6), x : x + w]
            eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 5)

            detection_score = 0

            face_center_y = y + h // 2
            frame_height = frame.shape[0]
            face_position_ratio = face_center_y / frame_height
            if face_position_ratio > 0.58:
                detection_score += 2
            elif face_position_ratio > 0.52:
                detection_score += 1

            aspect_ratio = h / w
            if aspect_ratio < 1.1:
                detection_score += 1

            if len(eyes) >= 2:
                eye_y_positions = [y + ey + eh // 2 for (ex, ey, ew, eh) in eyes]
                avg_eye_y = sum(eye_y_positions) / len(eye_y_positions)
                eye_position_in_face = (avg_eye_y - y) / h
                if eye_position_in_face > 0.6:
                    detection_score += 2
                elif eye_position_in_face > 0.52:
                    detection_score += 1

                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(
                        roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2
                    )
            else:
                detection_score += 2

            return detection_score >= 3

        return False

    # ---------------- Video overlay helpers ----------------

    def _ensure_video_open(self):
        if self.video_cap is not None:
            return
        if not os.path.exists(self.rickroll_video_path):
            print(f"Warning: video not found: {self.rickroll_video_path}")
            return

        cap = cv2.VideoCapture(self.rickroll_video_path)
        if not cap.isOpened():
            print("Warning: could not open rickroll video with OpenCV")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        self.video_fps = float(fps) if fps and fps > 1 else 30.0

        self.video_cap = cap
        self.video_last_frame_time = 0.0
        self.video_frame = None

    def _close_video(self):
        if self.video_cap is not None:
            try:
                self.video_cap.release()
            except Exception:
                pass
        self.video_cap = None
        self.video_frame = None

    def _read_video_frame_throttled(self):
        if self.video_cap is None:
            return None

        now = time.time()
        min_dt = 1.0 / max(self.video_fps, 1.0)
        if self.video_frame is not None and (now - self.video_last_frame_time) < min_dt:
            return self.video_frame

        ok, frame = self.video_cap.read()
        if not ok or frame is None:
            self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.video_cap.read()
            if not ok or frame is None:
                return self.video_frame

        self.video_last_frame_time = now
        self.video_frame = frame
        return frame

    def overlay_video(self, webcam_frame):
        self._ensure_video_open()
        if self.video_cap is None:
            return webcam_frame

        vid = self._read_video_frame_throttled()
        if vid is None:
            return webcam_frame

        h, w = webcam_frame.shape[:2]
        vid_resized = cv2.resize(vid, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(
            vid_resized, self.overlay_alpha, webcam_frame, 1.0 - self.overlay_alpha, 0
        )

    # ---------------- Audio helpers (afplay) ----------------

    def start_audio(self):
        # macOS only
        if os.name != "posix" or os.uname().sysname != "Darwin":
            return

        if self.audio_process is not None and self.audio_process.poll() is None:
            return  # already playing

        if not os.path.exists(self.rickroll_audio_path):
            print(f"Warning: audio not found: {self.rickroll_audio_path}")
            return

        now = time.time()
        if now - self.last_audio_action < self.audio_action_cooldown_sec:
            return
        self.last_audio_action = now

        # -v sets volume (0..255). Adjust if too loud.
        self.audio_process = subprocess.Popen(
            ["afplay", "-v", "1.0", self.rickroll_audio_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def stop_audio(self):
        if self.audio_process is None:
            return

        now = time.time()
        if now - self.last_audio_action < self.audio_action_cooldown_sec:
            return
        self.last_audio_action = now

        try:
            self.audio_process.terminate()
        except Exception:
            pass
        self.audio_process = None

    # ---------------- UI ----------------

    def show_roast(self, frame):
        current_time = time.time()
        if current_time - self.last_roast_time > self.roast_cooldown:
            self.current_roast = random.choice(self.roasts)
            self.last_roast_time = current_time

        overlay = frame.copy()
        h, w = frame.shape[:2]
        cv2.rectangle(overlay, (0, 0), (w, 150), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        cv2.putText(
            frame,
            "DOOMSCROLLING DETECTED!",
            (max(10, w // 2 - 250), 50),
            cv2.FONT_HERSHEY_DUPLEX,
            1.0,
            (255, 255, 255),
            3,
        )
        cv2.putText(
            frame,
            self.current_roast,
            (max(10, w // 2 - 300), 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

    # ---------------- Main loop ----------------

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return

        print("Doomscrolling Blocker Started! Press 'q' to quit.")

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            raw = (
                self.detect_doomscroll_dlib(frame, gray)
                if self.use_dlib
                else self.detect_doomscroll_opencv(frame, gray)
            )

            raw_val = 1.0 if raw else 0.0
            self.doom_ema = (
                1.0 - self.ema_alpha
            ) * self.doom_ema + self.ema_alpha * raw_val

            now = time.time()
            doom_candidate = self.doom_ema >= self.start_threshold
            normal_candidate = self.doom_ema <= self.stop_threshold

            # Enter doom mode
            if not self.is_doom_mode and doom_candidate:
                if self.doom_candidate_since is None:
                    self.doom_candidate_since = now
                if now - self.doom_candidate_since >= self.start_hold_sec:
                    self.is_doom_mode = True
                    self.normal_candidate_since = None
                    self.doom_candidate_since = None
                    self.start_audio()
            else:
                self.doom_candidate_since = None

            # Exit doom mode
            if self.is_doom_mode and normal_candidate:
                if self.normal_candidate_since is None:
                    self.normal_candidate_since = now
                if now - self.normal_candidate_since >= self.stop_hold_sec:
                    self.is_doom_mode = False
                    self.normal_candidate_since = None
                    self.doom_candidate_since = None
                    self.stop_audio()
                    self._close_video()  # optional: free resources when not doom-mode
            else:
                self.normal_candidate_since = None

            # Render
            if self.is_doom_mode:
                frame = self.overlay_video(frame)
                self.show_roast(frame)
            else:
                cv2.putText(
                    frame,
                    "Good posture! Keep it up!",
                    (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            cv2.putText(
                frame,
                f"doom_ema={self.doom_ema:.2f} raw={int(raw)}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )

            cv2.imshow("Doomscrolling Blocker", frame)

            if cv2.waitKey(5) & 0xFF == ord("q"):
                break

        self.stop_audio()
        self._close_video()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    DoomscrollDetector().run()
