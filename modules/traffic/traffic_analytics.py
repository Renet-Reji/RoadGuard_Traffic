import os
import sys
import time
from collections import defaultdict, deque
import cv2
import numpy as np

# Add the main RoadGuard folder to Python's search path so we can import Step 2's VehicleTracker
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Reuse Step 2's tracker instead of rewriting YOLO and ROI logic here
from modules.traffic.vehicle_tracking import VehicleTracker


class TrafficAnalytics:
    def __init__(self, fps=30.0, stop_pixel_thresh=10.0):
        # Store the video frame rate so we can convert frame counts into real seconds
        self.fps = max(float(fps), 1.0)

        # Keep roughly 1 second of past (cx, cy) positions for every vehicle
        self.history_len = max(int(self.fps), 10)

        # If a vehicle moves fewer pixels per second than this, mark it as stopped
        self.stop_pixel_thresh = stop_pixel_thresh

        # Maps track_id -> conveyor belt (deque) of recent (cx, cy) center points
        self.track_history = defaultdict(lambda: deque(maxlen=self.history_len))

        # Maps track_id -> how many consecutive frames this vehicle has been stopped
        self.wait_frames = defaultdict(int)

        # Maps track_id -> how many frames this vehicle has been missing from the ROI
        self.missing_frames = defaultdict(int)
    
    
    def _cleanup_stale_tracks(self, active_ids):
        # Allow a vehicle to disappear for up to 2 seconds (matching ByteTrack's buffer)
        max_missing = int(self.fps * 2)

        # Loop over a static copy of stored IDs so we can safely delete old ones
        for track_id in list(self.track_history.keys()):
            if track_id not in active_ids:
                # Vehicle was not seen in this frame, so increment its missing counter
                self.missing_frames[track_id] += 1

                # If gone for over 2 seconds, erase its history and wait timer to free RAM
                if self.missing_frames[track_id] > max_missing:
                    del self.track_history[track_id]
                    self.wait_frames.pop(track_id, None)
                    self.missing_frames.pop(track_id, None)
            else:
                # Vehicle is visible again, so reset its missing counter to zero
                self.missing_frames[track_id] = 0
    
    
    def update(self, detections):
        # Collect all vehicle IDs currently visible inside the ROI zones
        active_ids = {det["track_id"] for det in detections}

        # Remove vehicles that left the ROI more than 2 seconds ago
        self._cleanup_stale_tracks(active_ids)

        # Prepare empty counters for each ROI zone (e.g., Approach_1, Approach_2)
        zone_stats = defaultdict(lambda: {
            "vehicle_count": 0,
            "queue_length": 0,
            "wait_times": [],
            "speeds_px": [],
        })

        # Will hold the original detection data PLUS movement and wait-time fields
        enriched_detections = []

        for det in detections:
            track_id = det["track_id"]
            cx, cy = det["center"]
            zone = det.get("zone", "Approach_1")

            # Push the vehicle's current center point onto its 1-second conveyor belt
            history = self.track_history[track_id]
            history.append((cx, cy))

            # Wait until we have at least 5 frames of history before judging movement
            if len(history) >= 5:
                # Compare oldest saved position (x0, y0) with current position (cx, cy)
                x0, y0 = history[0]
                displacement = float(np.hypot(cx - x0, cy - y0))

                # Convert pixel distance into pixels-per-second based on how many frames elapsed
                elapsed_sec = len(history) / self.fps
                speed_px_per_sec = displacement / max(elapsed_sec, 1e-3)

                # If moving slower than our threshold, classify this vehicle as stopped/queued
                is_stopped = speed_px_per_sec < self.stop_pixel_thresh
            else:
                # Brand-new detection (under 5 frames): assume moving until enough history builds
                speed_px_per_sec = self.stop_pixel_thresh
                is_stopped = False

            # Increment wait counter while stopped; reset immediately when the vehicle moves
            if is_stopped:
                self.wait_frames[track_id] += 1
            else:
                self.wait_frames[track_id] = 0

            # Convert stopped frames into seconds
            wait_sec = self.wait_frames[track_id] / self.fps

            # Add this vehicle's numbers into its ROI zone bucket
            stats = zone_stats[zone]
            stats["vehicle_count"] += 1
            stats["speeds_px"].append(speed_px_per_sec)
            if is_stopped:
                stats["queue_length"] += 1
                stats["wait_times"].append(wait_sec)

            # Copy the detection dict and attach our new analytics fields
            det_copy = det.copy()
            det_copy["speed_px"] = speed_px_per_sec
            det_copy["is_stopped"] = is_stopped
            det_copy["wait_sec"] = wait_sec
            enriched_detections.append(det_copy)

        # Compute clean summary numbers for each ROI zone
        zone_summary = {}
        for zone, stats in zone_stats.items():
            zone_summary[zone] = {
                "vehicle_count": stats["vehicle_count"],
                "queue_length": stats["queue_length"],
                "avg_wait_sec": float(np.mean(stats["wait_times"])) if stats["wait_times"] else 0.0,
                "max_wait_sec": float(np.max(stats["wait_times"])) if stats["wait_times"] else 0.0,
                "avg_speed_px": float(np.mean(stats["speeds_px"])) if stats["speeds_px"] else 0.0,
            }

        return enriched_detections, zone_summary


if __name__ == "__main__":
    video_path = "data/videos/traffic.mp4"
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise FileNotFoundError(f"Video not found at {video_path}")

    # Read the video's native frame rate so wait timers stay accurate in real seconds
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Skip frame 1 in case the first frame of the test clip is corrupted
    cap.read()

    # Initialize Step 2 (Eyes: YOLO + ByteTrack + ROI) and Step 3 (Brain: Queue & Wait Analytics)
    tracker = VehicleTracker(model_path="models/yolo11s.pt", device=0)
    analytics = TrafficAnalytics(fps=video_fps, stop_pixel_thresh=10.0)

    prev_time = time.time()
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            if frame_count == 0:
                print("Could not read any frames from video")
                break
            # Loop back to start when the video finishes
            cap.set(cv2.CAP_PROP_POS_FRAMES, 1)
            continue

        frame_count += 1

        # Step 2: Detect and track vehicles inside the ROI zones
        # Note: If you updated track_frame() to return only detections, remove ', _' below
        detections, _ = tracker.track_frame(frame)

        # Step 3: Compute movement speed, stopped status, queue length, and waiting times
        enriched, zone_summary = analytics.update(detections)

        annotated = frame.copy()

        # Draw yellow ROI zone outlines
        for zone_name, polygon in tracker.zones.items():
            cv2.polylines(annotated, [polygon], True, (0, 255, 255), 2)

        # Draw each ROI vehicle: RED if stopped/queued, GREEN if moving
        for det in enriched:
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = det["center"]

            if det["is_stopped"]:
                color = (0, 0, 255)  # Red (BGR format in OpenCV)
                label = f"ID:{det['track_id']} WAIT {det['wait_sec']:.1f}s"
            else:
                color = (0, 255, 0)  # Green
                label = f"ID:{det['track_id']} {det['class_name']}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.circle(annotated, (cx, cy), 4, color, -1)
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                2,
            )

        # Calculate real-time processing FPS
        now = time.time()
        proc_fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # Draw the top-left HUD showing FPS and per-zone traffic stats
        y_offset = 35
        cv2.putText(
            annotated,
            f"Processing FPS: {proc_fps:.1f}",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
        )

        for zone_name, metrics in zone_summary.items():
            y_offset += 32
            summary_text = (
                f"{zone_name} | Count: {metrics['vehicle_count']} | "
                f"Queue: {metrics['queue_length']} | "
                f"Avg Wait: {metrics['avg_wait_sec']:.1f}s"
            )
            cv2.putText(
                annotated,
                summary_text,
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

        cv2.imshow("RoadGuard - Step 3: Queue & Wait Tracking", annotated)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()