import argparse
import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from fork_tracker import ForkTracker


@dataclass
class LineFollowerConfig:
    # --- Step 1: Illumination-Invariant Preprocessing ---
    # Modes: "dark_line" (black on light), "light_line" (white on dark),
    #        "color_hsv", "color_lab"
    branch: Optional[str] = None  # Select from onboard marker logic before a fork
    track_mode: str = "dark_line"
    # "normalized_otsu" keeps thick single lines solid (no hollow/edge-only splits)
    # "otsu" or "adaptive" are also available
    thresh_method: str = "normalized_otsu"
    blur_ksize: int = 5
    bg_morph_ksize: int = 41         # Background estimation kernel (on 1/4-scaled frame)
    min_line_contrast: int = 35      # Prevents Otsu noise on an empty floor
    adaptive_block_size: int = 151   # Fallback if thresh_method == "adaptive"
    adaptive_c: int = 12

    # Color thresholds (used only for "color_hsv" / "color_lab")
    color_lower: Tuple[int, int, int] = (20, 100, 100)
    color_upper: Tuple[int, int, int] = (35, 255, 255)

    # --- Step 2: Morphological Cleanup ---
    morph_open_ksize: int = 5        # Removes isolated dirt specks
    morph_close_ksize: int = 11      # Bridges glare/reflections inside the single line

    # --- Step 3: 6 ROIs Across the Whole Frame ---
    roi_bottom_ratio: float = 1.0    # 1.0 = whole frame (top to bottom)
    num_slices: int = 6              # 6 horizontal ROIs (0 = bottom, 5 = top)

    # --- Step 4: Temporal & Spatial Filtering (Resolution-Independent Ratios) ---
    min_area_ratio: float = 0.003    # Min contour area as fraction of one ROI slice
    max_area_ratio: float = 0.55     # Max contour area as fraction of one ROI slice
    max_x_jump_ratio: float = 0.22   # Max horizontal jump per frame (fraction of width)
    max_missed_before_reset: int = 8 # Frames before resetting spatial lock on a slice
    recovery_steer_strength: float = 0.75

    # --- Step 5: Dual-Error PID Control ---
    weight_lateral: float = 0.60
    weight_heading: float = 0.40
    kp: float = 0.85
    ki: float = 0.05
    kd: float = 0.12
    integral_limit: float = 0.50


class PIDController:
    def __init__(self, kp: float, ki: float, kd: float, integral_limit: float = 0.5):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.integral = 0.0
        self.prev_error: Optional[float] = None

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = None

    def update(self, error: float, dt: float, freeze_integral: bool = False) -> float:
        dt = max(dt, 1e-6)
        p_term = self.kp * error

        if not freeze_integral:
            self.integral += error * dt
            self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))
        i_term = self.ki * self.integral

        d_term = 0.0 if self.prev_error is None else self.kd * ((error - self.prev_error) / dt)
        self.prev_error = error

        output = p_term + i_term + d_term
        return max(-1.0, min(1.0, output))


@dataclass
class TrackingState:
    prev_x: List[Optional[float]] = field(default_factory=list)
    missed_frames: List[int] = field(default_factory=list)
    last_turn_direction: float = 0.0
    last_valid_steering: float = 0.0
    in_recovery: bool = False


class RobustLineFollower:
    def __init__(self, config: LineFollowerConfig):
        self.cfg = config
        self.fork_tracker = ForkTracker(config.branch, config.num_slices)
        self.fork_detected = False
        self.needs_branch_decision = False
        self.tracking_uncertain = False  # A gait controller must stop when True
        self.pid = PIDController(
            kp=config.kp,
            ki=config.ki,
            kd=config.kd,
            integral_limit=config.integral_limit,
        )
        self.state = TrackingState(
            prev_x=[None] * config.num_slices,
            missed_frames=[0] * config.num_slices,
        )
        self.open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (config.morph_open_ksize, config.morph_open_ksize)
        )
        self.close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (config.morph_close_ksize, config.morph_close_ksize)
        )
        bg_k = config.bg_morph_ksize | 1
        self.bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))

    # ------------------------------------------------------------------
    # Step 1: Illumination-Invariant Preprocessing (Solid Single Line)
    # ------------------------------------------------------------------
    def preprocess(self, roi_bgr: np.ndarray) -> np.ndarray:
        k = self.cfg.blur_ksize | 1

        if self.cfg.track_mode in ("color_hsv", "color_lab"):
            blurred = cv2.GaussianBlur(roi_bgr, (k, k), 0)
            space = cv2.COLOR_BGR2HSV if self.cfg.track_mode == "color_hsv" else cv2.COLOR_BGR2LAB
            converted = cv2.cvtColor(blurred, space)
            return cv2.inRange(
                converted,
                np.array(self.cfg.color_lower, dtype=np.uint8),
                np.array(self.cfg.color_upper, dtype=np.uint8),
            )

        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (k, k), 0)
        is_dark = self.cfg.track_mode == "dark_line"

        if self.cfg.thresh_method == "normalized_otsu":
            h, w = blurred.shape
            small = cv2.resize(blurred, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)

            if is_dark:
                # Morphological closing erases dark tape, leaving pure floor lighting map
                bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, self.bg_kernel)
                bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
                norm = cv2.divide(blurred, np.maximum(bg, 1), scale=255)
                min_v, max_v, _, _ = cv2.minMaxLoc(norm)
                if (max_v - min_v) < self.cfg.min_line_contrast:
                    return np.zeros_like(norm)
                _, mask = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            else:
                # Morphological opening erases bright tape, leaving dark floor lighting map
                bg_small = cv2.morphologyEx(small, cv2.MORPH_OPEN, self.bg_kernel)
                bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
                diff = cv2.subtract(blurred, bg)
                _, max_v, _, _ = cv2.minMaxLoc(diff)
                if max_v < self.cfg.min_line_contrast:
                    return np.zeros_like(diff)
                _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return mask

        if self.cfg.thresh_method == "adaptive":
            thresh_type = cv2.THRESH_BINARY_INV if is_dark else cv2.THRESH_BINARY
            block_size = self.cfg.adaptive_block_size | 1
            return cv2.adaptiveThreshold(
                blurred,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                thresh_type,
                block_size,
                self.cfg.adaptive_c if is_dark else -self.cfg.adaptive_c,
            )

        # Plain Otsu fallback
        thresh_type = (cv2.THRESH_BINARY_INV if is_dark else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
        _, mask = cv2.threshold(blurred, 0, 255, thresh_type)
        return mask

    # ------------------------------------------------------------------
    # Step 2: Morphological Cleanup
    # ------------------------------------------------------------------
    def morphological_cleanup(self, mask: np.ndarray) -> np.ndarray:
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self.close_kernel)
        return closed

    # ------------------------------------------------------------------
    # Steps 3 & 4: 6-Slice ROI Tracking + Temporal & Spatial Filtering
    # ------------------------------------------------------------------
    def extract_slice_centroids(
        self, mask: np.ndarray, debug_roi: Optional[np.ndarray] = None
    ) -> List[Optional[Tuple[float, float]]]:
        roi_h, roi_w = mask.shape
        n = self.cfg.num_slices
        slice_h = roi_h // n

        slice_area = roi_w * slice_h
        min_area = slice_area * self.cfg.min_area_ratio
        max_area = slice_area * self.cfg.max_area_ratio
        max_jump_px = roi_w * self.cfg.max_x_jump_ratio

        # Ordered bottom (ROI 0) to top (ROI N-1)
        centroids: List[Optional[Tuple[float, float]]] = [None] * n

        for idx in range(n):
            y2 = roi_h - idx * slice_h
            y1 = 0 if idx == n - 1 else (y2 - slice_h)
            band = mask[y1:y2, :]

            contours, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            best_area = -1.0
            best_centroid: Optional[Tuple[float, float]] = None
            best_cnt = None
            prev_x = self.state.prev_x[idx]

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area or area > max_area:
                    if debug_roi is not None:
                        cv2.drawContours(debug_roi[y1:y2, :], [cnt], -1, (0, 0, 255), 1)
                    continue

                m = cv2.moments(cnt)
                if m["m00"] <= 1e-6:
                    continue

                cx = m["m10"] / m["m00"]
                cy = y1 + (m["m01"] / m["m00"])

                if prev_x is not None and abs(cx - prev_x) > max_jump_px:
                    if debug_roi is not None:
                        cv2.drawContours(debug_roi[y1:y2, :], [cnt], -1, (0, 140, 255), 2)
                    continue

                if area > best_area:
                    best_area = area
                    best_centroid = (cx, cy)
                    best_cnt = cnt

            if best_centroid is not None:
                centroids[idx] = best_centroid
                self.state.prev_x[idx] = best_centroid[0]
                self.state.missed_frames[idx] = 0

                if debug_roi is not None and best_cnt is not None:
                    # Filled semi-transparent green overlay to confirm solid single-line lock
                    overlay = debug_roi[y1:y2, :].copy()
                    cv2.drawContours(overlay, [best_cnt], -1, (0, 220, 0), -1)
                    cv2.addWeighted(overlay, 0.30, debug_roi[y1:y2, :], 0.70, 0, debug_roi[y1:y2, :])
                    cv2.drawContours(debug_roi[y1:y2, :], [best_cnt], -1, (0, 255, 0), 2)
                    cv2.circle(
                        debug_roi,
                        (int(best_centroid[0]), int(best_centroid[1])),
                        6,
                        (0, 255, 255),
                        -1,
                    )
            else:
                self.state.missed_frames[idx] += 1
                if self.state.missed_frames[idx] >= self.cfg.max_missed_before_reset:
                    self.state.prev_x[idx] = None

            if debug_roi is not None:
                cv2.line(debug_roi, (0, y1), (roi_w, y1), (110, 110, 110), 1)
                cv2.putText(
                    debug_roi,
                    f"ROI {idx}",
                    (8, y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (180, 180, 180),
                    1,
                )

        return centroids

    # ------------------------------------------------------------------
    # Step 5: Dual-Error PID Control & Sharp-Turn Recovery
    # ------------------------------------------------------------------
    def compute_control(
        self,
        centroids: List[Optional[Tuple[float, float]]],
        roi_w: int,
        dt: float,
    ) -> Tuple[float, float, float, float, float]:
        """
        Returns: (steering, line_error_px, lateral_error, heading_error, combined_error)
        """
        img_center_x = roi_w / 2.0
        bottom_pt = centroids[0]

        if bottom_pt is None:
            self.state.in_recovery = True
            self.pid.update(self.pid.prev_error or 0.0, dt, freeze_integral=True)

            if self.state.last_turn_direction != 0.0:
                held_steer = math.copysign(
                    max(abs(self.state.last_valid_steering), self.cfg.recovery_steer_strength),
                    self.state.last_turn_direction,
                )
            else:
                held_steer = 0.0

            return max(-1.0, min(1.0, held_steer)), 0.0, 0.0, 0.0, 0.0

        self.state.in_recovery = False
        bx, by = bottom_pt

        # Single-line lateral error (pixels and normalized [-1, +1])
        line_error_px = bx - img_center_x
        e_lat = max(-1.0, min(1.0, line_error_px / img_center_x))

        # Lookahead heading angle from upper ROIs (ROI 1..5)
        upper_pts = [pt for pt in centroids[1:] if pt is not None]
        if upper_pts:
            ux = sum(p[0] for p in upper_pts) / len(upper_pts)
            uy = sum(p[1] for p in upper_pts) / len(upper_pts)
            dx = ux - bx
            dy = max(1.0, by - uy)
            e_head = max(-1.0, min(1.0, math.atan2(dx, dy) / (math.pi / 2.0)))
        else:
            e_head = 0.0

        combined_error = self.cfg.weight_lateral * e_lat + self.cfg.weight_heading * e_head
        steering = self.pid.update(combined_error, dt, freeze_integral=False)

        if abs(e_lat) > 0.05:
            self.state.last_turn_direction = 1.0 if e_lat > 0 else -1.0
        elif abs(steering) > 0.05:
            self.state.last_turn_direction = 1.0 if steering > 0 else -1.0
        self.state.last_valid_steering = steering

        return steering, line_error_px, e_lat, e_head, combined_error

    # ------------------------------------------------------------------
    # Full Pipeline
    # ------------------------------------------------------------------
    def process_frame(
        self, frame: np.ndarray, dt: float, draw_debug: bool = True
    ) -> Tuple[float, float, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Returns: (steering, line_error_px, debug_vis, clean_mask)
        """
        h, w = frame.shape[:2]
        roi_y1 = int(h * (1.0 - self.cfg.roi_bottom_ratio))
        roi_bgr = frame[roi_y1:h, :]

        raw_mask = self.preprocess(roi_bgr)
        clean_mask = self.morphological_cleanup(raw_mask)

        debug_vis = frame.copy() if draw_debug else None
        debug_roi = debug_vis[roi_y1:h, :] if debug_vis is not None else None
        result = self.fork_tracker.trace(clean_mask)
        centroids = result.centroids
        self.fork_detected = result.fork_detected
        self.needs_branch_decision = result.needs_decision
        self.tracking_uncertain = result.tracking_uncertain
        if debug_roi is not None:
            # Highlight all segmented line pixels, including unselected branches.
            # The cyan spine below is the selected path, not the green mask.
            selected_pixels = clean_mask > 0
            tint = np.empty_like(debug_roi)
            tint[:] = (0, 200, 0)
            blended = cv2.addWeighted(debug_roi, 0.55, tint, 0.45, 0)
            debug_roi[selected_pixels] = blended[selected_pixels]
            for idx in range(1, self.cfg.num_slices):
                y = debug_roi.shape[0] - idx * debug_roi.shape[0] // self.cfg.num_slices
                cv2.line(debug_roi, (0, y), (w - 1, y), (100, 100, 100), 1)
            for point in centroids:
                if point is not None:
                    cv2.circle(debug_roi, (int(point[0]), int(point[1])), 5, (0, 255, 255), -1)

        steering, err_px, e_lat, e_head, combined_err = self.compute_control(centroids, w, dt)

        # A motor controller must also check needs_branch_decision and stop;
        # zero steering alone does not command a robot to stop moving.
        if self.needs_branch_decision or self.tracking_uncertain:
            self.pid.reset()
            steering = 0.0

        if debug_vis is not None:
            self._draw_hud(
                debug_vis, roi_y1, centroids, steering, err_px, e_lat, e_head, combined_err
            )

        return steering, err_px, debug_vis, clean_mask

    def _draw_hud(
        self,
        vis: np.ndarray,
        roi_y1: int,
        centroids: List[Optional[Tuple[float, float]]],
        steering: float,
        err_px: float,
        e_lat: float,
        e_head: float,
        combined_err: float,
    ) -> None:
        h, w = vis.shape[:2]
        cx_mid = w // 2

        # Center reference line across the whole frame
        cv2.line(vis, (cx_mid, roi_y1), (cx_mid, h), (255, 255, 255), 1)

        # Connect valid centroids across all 6 ROIs to show single-line spine
        valid_pts = [
            (int(p[0]), int(p[1]) + roi_y1) for p in centroids if p is not None
        ]
        if len(valid_pts) >= 2:
            cv2.polylines(vis, [np.array(valid_pts, dtype=np.int32)], False, (255, 255, 0), 2)

        # Draw explicit Line Error arrow in ROI 0
        bottom_pt = centroids[0]
        if bottom_pt is not None:
            bx, by = int(bottom_pt[0]), int(bottom_pt[1]) + roi_y1
            cv2.arrowedLine(vis, (cx_mid, by), (bx, by), (0, 0, 255), 3, tipLength=0.18)
            cv2.putText(
                vis,
                f"Err: {err_px:+.0f}px",
                (min(cx_mid, bx) + 4, by - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )

        # Draw lookahead heading vector
        upper_pts = [p for p in centroids[1:] if p is not None]
        if bottom_pt is not None and upper_pts:
            bx, by = int(bottom_pt[0]), int(bottom_pt[1]) + roi_y1
            ux = int(sum(p[0] for p in upper_pts) / len(upper_pts))
            uy = int(sum(p[1] for p in upper_pts) / len(upper_pts)) + roi_y1
            cv2.arrowedLine(vis, (bx, by), (ux, uy), (255, 0, 255), 2, tipLength=0.12)

        # HUD banner
        cv2.rectangle(vis, (0, 0), (w, 86), (20, 20, 20), -1)
        status = "STOP: SELECT BRANCH" if self.needs_branch_decision else ("STOP: TRACK UNCERTAIN" if self.tracking_uncertain else ("FORK DETECTED" if self.fork_detected else ("HOLD_RECOVERY (LINE LOST)" if self.state.in_recovery else "TRACKING LINE")))
        color = (0, 80, 255) if (self.state.in_recovery or self.tracking_uncertain or self.needs_branch_decision) else (0, 255, 0)
        cv2.putText(vis, f"State: {status}", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.53, color, 1)
        preferred = self.fork_tracker.direction or "none"
        locked = self.fork_tracker.locked_direction or "none"
        cv2.putText(vis, f"Preference: {preferred} | Locked: {locked} | {self.fork_tracker.state}",
                    (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(
            vis,
            f"Line Err: {err_px:+.1f}px ({e_lat:+.2f}) | Head: {e_head:+.2f} | PID Err: {combined_err:+.2f} | Steer: {steering:+.2f}",
            (12, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1,
        )


def generate_synthetic_frame(t: float, width: int = 640, height: int = 480) -> np.ndarray:
    x_grad = np.linspace(145, 240, width, dtype=np.float32)
    y_grad = np.linspace(230, 155, height, dtype=np.float32)
    bg = np.outer(y_grad, np.ones(width, dtype=np.float32)) * 0.5 + x_grad * 0.5
    frame = cv2.cvtColor(np.clip(bg, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # Thick single black line (60px wide - would split into 2 edges with small adaptive block!)
    pts = []
    for y in range(0, height + 10, 10):
        x = int(width / 2 + 155 * math.sin(t * 1.4 + (height - y) * 0.006))
        pts.append((x, y))
    cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, (28, 28, 28), thickness=60)

    # Glare & dirt speck noise
    glare_y = int((height * 0.65) + 40 * math.sin(t * 2.0))
    cv2.circle(frame, (width // 2, glare_y), 14, (230, 230, 230), -1)
    cv2.circle(frame, (75, int(height * 0.8)), 4, (20, 20, 20), -1)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="6-ROI Robust Single-Line Follower")
    parser.add_argument("--source", type=str, default="0", help="Camera index or video path")
    parser.add_argument("--branch", choices=("left", "straight", "right"), default=None, help="Preselect branch (image-relative); omit to report a fork needing a decision")
    parser.add_argument("--demo", action="store_true", help="Run synthetic thick-line demo")
    args = parser.parse_args()

    cfg = LineFollowerConfig(branch=args.branch)
    follower = RobustLineFollower(cfg)

    cap = None
    if not args.demo:
        src = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {args.source}")

    prev_time = time.perf_counter()
    sim_t = 0.0

    try:
        while True:
            if args.demo:
                frame = generate_synthetic_frame(sim_t)
                sim_t += 0.033
                time.sleep(0.03)
            else:
                ret, frame = cap.read()
                if not ret:
                    break

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now

            steering, line_err_px, debug_vis, clean_mask = follower.process_frame(
                frame, dt, draw_debug=True
            )

            if debug_vis is not None:
                cv2.imshow("6-ROI Single-Line Follower", debug_vis)
            if clean_mask is not None:
                cv2.imshow("Clean Solid Line Mask", clean_mask)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()