from collections import deque
import cv2
import numpy as np
from typing import Dict, List, Optional


class ActiveLivenessVerifier:
    """
    High-Responsiveness Active Liveness Verifier (Head Turn + Smile + Eye Blink):
    - Uses baseline-calibrated 3D yaw & asymmetry for symmetric Left/Right head turns.
    - Uses pupil-darkness contrast (free of closed-eyelash Sobel artifacts) + rolling open-eye ref for blinks.
    - Uses multi-cue Smile detection (corner widening + cheek/lip lift + teeth/mouth-open variance).
    - Includes automatic neutral-gate recovery so posture drift never deadlocks subsequent challenges.
    """
    CHALLENGE_POOL = [
        ("TURN_LEFT", "Challenge: Turn Head LEFT"),
        ("TURN_RIGHT", "Challenge: Turn Head RIGHT"),
        ("SMILE", "Challenge: SMILE / Open Mouth Slightly"),
        ("BLINK_EYES", "Challenge: BLINK Eyes (Close for 0.5s)")
    ]

    def __init__(
        self,
        challenge_timeout_sec: float = 9.0,
        max_retries: int = 2,
        passive_window_size: int = 12
    ) -> None:
        self.challenge_timeout_sec = challenge_timeout_sec
        self.max_retries = max_retries
        self.passive_scores: deque = deque(maxlen=passive_window_size)

        self.calib_yaw: List[float] = []
        self.calib_asym: List[float] = []
        self.calib_smile: List[float] = []
        self.calib_mouth_lip: List[float] = []
        self.calib_eye_darkness: List[float] = []
        self.calib_mouth_tex: List[float] = []
        self.is_calibrated: bool = False

        self.baseline_yaw: float = 0.0
        self.baseline_asym: float = 0.0
        self.baseline_mouth_ratio: float = 0.80
        self.baseline_mouth_lip: float = 0.70
        self.baseline_eye_darkness: float = 15.0
        self.baseline_mouth_tex: float = 12.0

        self.open_eye_ref: float = 15.0
        self.prev_eye_darkness: Optional[float] = None
        self.consecutive_pass_frames: int = 0
        self.neutral_hold_frames: int = 0
        self.neutral_wait_frames: int = 0
        self.waiting_for_neutral: bool = False
        self.replay_desync_detected: bool = False

    @staticmethod
    def analyze_pose_and_expression(frame: np.ndarray, face_row: np.ndarray) -> Dict[str, float]:
        lms = face_row[4:14].reshape((5, 2))
        r_eye, l_eye, nose, r_mouth, l_mouth = lms[0], lms[1], lms[2], lms[3], lms[4]

        inter_ocular = float(np.linalg.norm(l_eye - r_eye)) + 1e-5
        eye_mid = 0.5 * (r_eye + l_eye)
        mouth_mid = 0.5 * (r_mouth + l_mouth)

        # 1. Head Yaw & 3D Asymmetry
        yaw_ratio = float((nose[0] - eye_mid[0]) / inter_ocular)
        dist_nose_reye = float(np.linalg.norm(nose - r_eye))
        dist_nose_leye = float(np.linalg.norm(nose - l_eye))
        asymmetry_3d = (dist_nose_leye - dist_nose_reye) / inter_ocular

        # 2. Multi-Cue Smile Metrics
        mouth_width = float(np.linalg.norm(l_mouth - r_mouth))
        smile_ratio = mouth_width / inter_ocular
        nose_to_mouth_norm = float((mouth_mid[1] - nose[1]) / inter_ocular)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape

        mx1 = max(0, int(min(r_mouth[0], l_mouth[0])))
        mx2 = min(w, int(max(r_mouth[0], l_mouth[0])))
        my_center = int(mouth_mid[1])
        mh_pad = max(5, int(inter_ocular * 0.12))
        mouth_patch = gray[max(0, my_center - mh_pad):min(h, my_center + mh_pad), mx1:mx2]
        mouth_tex = float(np.std(mouth_patch)) if mouth_patch.size > 0 else 12.0

        # 3. Pupil-Darkness Eye Openness Detector (avoids closed-eyelash horizontal Sobel spikes)
        rx_pad = max(6, int(inter_ocular * 0.14))
        ry_pad = max(3, int(inter_ocular * 0.08))
        eye_scores: List[float] = []
        for ex, ey in (r_eye, l_eye):
            ix, iy = int(ex), int(ey)
            epatch = gray[max(0, iy - ry_pad):min(h, iy + ry_pad), max(0, ix - rx_pad):min(w, ix + rx_pad)]
            if epatch.size > 0:
                mean_val = float(np.mean(epatch))
                p85 = float(np.percentile(epatch, 85))
                p15 = float(np.percentile(epatch, 15))
                # Dark pupil pulls p15 well below mean; closed eyelid skin raises p15 toward mean
                pupil_contrast = max(0.0, mean_val - p15) + 0.5 * max(0.0, p85 - p15)
                eye_scores.append(pupil_contrast)
        eye_openness = float(np.mean(eye_scores)) if eye_scores else 25.0

        return {
            "yaw_ratio": yaw_ratio,
            "asymmetry_3d": asymmetry_3d,
            "pitch_ratio": nose_to_mouth_norm,
            "smile_ratio": smile_ratio,
            "mouth_tex": mouth_tex,
            "eye_openness": eye_openness,
            "inter_ocular": inter_ocular
        }

    def update_calibration(self, pose: Dict[str, float]) -> bool:
        if self.is_calibrated:
            return True
        self.calib_yaw.append(pose["yaw_ratio"])
        self.calib_asym.append(pose["asymmetry_3d"])
        self.calib_smile.append(pose["smile_ratio"])
        self.calib_mouth_lip.append(pose["pitch_ratio"])
        self.calib_eye_darkness.append(pose["eye_openness"])
        self.calib_mouth_tex.append(pose["mouth_tex"])

        if len(self.calib_yaw) >= 6:
            self.baseline_yaw = float(np.median(self.calib_yaw))
            self.baseline_asym = float(np.median(self.calib_asym))
            self.baseline_mouth_ratio = float(np.median(self.calib_smile))
            self.baseline_mouth_lip = float(np.median(self.calib_mouth_lip))
            # Use 75th percentile for eye baseline so a blink during calibration doesn't lower it
            self.baseline_eye_darkness = float(np.percentile(self.calib_eye_darkness, 75))
            self.open_eye_ref = self.baseline_eye_darkness
            self.baseline_mouth_tex = float(np.median(self.calib_mouth_tex))
            self.prev_eye_darkness = self.baseline_eye_darkness
            self.is_calibrated = True
        return self.is_calibrated

    def check_challenge_satisfied(
        self,
        challenge_code: str,
        pose: Dict[str, float]
    ) -> bool:
        if not self.is_calibrated:
            self.update_calibration(pose)
            return False

        delta_yaw = pose["yaw_ratio"] - self.baseline_yaw
        delta_asym = pose["asymmetry_3d"] - self.baseline_asym
        delta_smile = pose["smile_ratio"] - self.baseline_mouth_ratio
        delta_lip_lift = self.baseline_mouth_lip - pose["pitch_ratio"]
        delta_mouth_tex = pose["mouth_tex"] - self.baseline_mouth_tex
        eye_open = pose["eye_openness"]

        # Return-to-center gate after head turns, with auto-recovery against posture drift
        if self.waiting_for_neutral:
            self.neutral_wait_frames += 1
            if abs(delta_yaw) < 0.15:
                self.neutral_hold_frames += 1
                if self.neutral_hold_frames >= 1:
                    self.waiting_for_neutral = False
                    self.neutral_hold_frames = 0
                    self.neutral_wait_frames = 0
            elif self.neutral_wait_frames >= 20:
                # Re-center baseline if user shifted posture so challenges never deadlock
                self.baseline_yaw = pose["yaw_ratio"]
                self.baseline_asym = pose["asymmetry_3d"]
                self.waiting_for_neutral = False
                self.neutral_hold_frames = 0
                self.neutral_wait_frames = 0
            else:
                self.neutral_hold_frames = 0
            self.prev_eye_darkness = eye_open
            return False

        frame_matched = False
        if challenge_code == "TURN_LEFT":
            frame_matched = ((delta_yaw > 0.10) and (abs(delta_asym) > 0.08)) or (delta_yaw > 0.13)
        elif challenge_code == "TURN_RIGHT":
            frame_matched = ((delta_yaw < -0.10) and (abs(delta_asym) > 0.08)) or (delta_yaw < -0.13)
        elif challenge_code == "SMILE":
            wide_enough = delta_smile >= 0.024
            lifted_smile = (delta_smile >= 0.014) and (delta_lip_lift >= 0.010)
            teeth_or_open = (delta_mouth_tex >= 3.0) and (delta_smile >= 0.008)
            frame_matched = wide_enough or lifted_smile or teeth_or_open
        elif challenge_code == "BLINK_EYES":
            prev_val = self.prev_eye_darkness if self.prev_eye_darkness is not None else self.open_eye_ref
            # Slowly track open-eye reference upward if lighting brightens
            if eye_open > self.open_eye_ref:
                self.open_eye_ref = 0.7 * self.open_eye_ref + 0.3 * eye_open
            drop_from_ref = eye_open < (self.open_eye_ref * 0.90)
            sudden_blink = eye_open < (prev_val * 0.91)
            frame_matched = (drop_from_ref or sudden_blink) and (abs(delta_yaw) < 0.22)

        self.prev_eye_darkness = eye_open

        if frame_matched:
            self.consecutive_pass_frames += 1
        else:
            self.consecutive_pass_frames = max(0, self.consecutive_pass_frames - 1)

        required_hold = 1 if challenge_code == "BLINK_EYES" else 2
        if self.consecutive_pass_frames >= required_hold:
            self.consecutive_pass_frames = 0
            if challenge_code in ("TURN_LEFT", "TURN_RIGHT"):
                self.waiting_for_neutral = True
                self.neutral_hold_frames = 0
                self.neutral_wait_frames = 0
            return True
        return False

    def reset_session(self) -> None:
        self.passive_scores.clear()
        self.calib_yaw.clear()
        self.calib_asym.clear()
        self.calib_smile.clear()
        self.calib_mouth_lip.clear()
        self.calib_eye_darkness.clear()
        self.calib_mouth_tex.clear()
        self.is_calibrated = False
        self.baseline_asym = 0.0
        self.open_eye_ref = 15.0
        self.prev_eye_darkness = None
        self.consecutive_pass_frames = 0
        self.neutral_hold_frames = 0
        self.neutral_wait_frames = 0
        self.waiting_for_neutral = False
        self.replay_desync_detected = False

    def add_passive_score(self, score: float) -> float:
        self.passive_scores.append(score)
        return float(np.mean(self.passive_scores))
