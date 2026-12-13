import json
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO

# COCO vehicle classes: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = [2, 3, 5, 7]

# Per-class minimum confidence scores (keeps bikes sensitive, blocks guardrail-as-truck errors)
CLASS_MIN_CONF = {
    2: 0.35,  # car
    3: 0.25,  # motorcycle (kept lower because two-wheelers are small on CCTV)
    5: 0.50,  # bus (large vehicle, real buses score higher than roadside structures)
    7: 0.55,  # truck (filters out guardrails/barriers mistaken for trailers)
}

# Per-class minimum (width, height) in pixels to ignore tiny horizon noise
CLASS_MIN_SIZE = {
    2: (35, 35),  # car
    3: (12, 15),  # motorcycle (narrower box allowed)
    5: (40, 40),  # bus
    7: (40, 40),  # truck
}


def load_roi_zones(config_path="config/roi_config.json"):
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r") as f:
        data = json.load(f)
    return {name: np.array(pts, np.int32) for name, pts in data.get("zones", {}).items()}


class VehicleTracker:
    def __init__(
        self,
        model_path="models/yolo11s.pt",
        tracker_cfg="config/bytetrack_roadguard.yaml",
        roi_config="config/roi_config.json",
        device=0,
        conf=0.15,
        imgsz=1280,
    ):
        self.model = YOLO(model_path)
        self.tracker_cfg = tracker_cfg
        self.zones = load_roi_zones(roi_config)
        self.device = device
        self.conf = conf
        self.imgsz = imgsz

    def _get_zone(self, cx, cy):
        #Return the name of the ROI zone containing (cx, cy), or None.
        if not self.zones:
            return "Full_Frame"
        point = (int(cx), int(cy))
        for zone_name, polygon in self.zones.items():
            if cv2.pointPolygonTest(polygon, point, False) >= 0:
                return zone_name
        return None

    def track_frame(self, frame):
        results = self.model.track(
            frame,
            tracker=self.tracker_cfg,
            persist=True,
            classes=VEHICLE_CLASSES,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        detections = []
        result = results[0]

        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.int().cpu().tolist()
            classes = result.boxes.cls.int().cpu().tolist()
            confs = result.boxes.conf.cpu().tolist()

            for box, track_id, cls_id, conf in zip(boxes, ids, classes, confs):
                # Skip any class outside our vehicle list
                if cls_id not in VEHICLE_CLASSES:
                    continue

                # Skip detections that fall below their class-specific confidence bar
                min_conf = CLASS_MIN_CONF.get(cls_id, 0.35)
                if conf < min_conf:
                    continue

                x1, y1, x2, y2 = map(int, box)
                width = x2 - x1
                height = y2 - y1

                # Skip detections smaller than their class-specific pixel size
                min_w, min_h = CLASS_MIN_SIZE.get(cls_id, (35, 35))
                if width < min_w or height < min_h:
                    continue

                # Compute bounding box center and check if it falls inside an ROI zone
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                zone = self._get_zone(cx, cy)
                if zone is None:
                    continue

                detections.append({
                    "track_id": track_id,
                    "class_id": cls_id,
                    "class_name": self.model.names[cls_id],
                    "conf": conf,
                    "bbox": (x1, y1, x2, y2),
                    "center": (cx, cy),
                    "zone": zone,
                })

        return detections, result


if __name__ == "__main__":
    video_path = "data/videos/traffic.mp4"
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise FileNotFoundError(f"Video not found at {video_path}")

    cap.read()  # Skip frame 1 in case it is corrupted
    tracker = VehicleTracker(model_path="models/yolo11s.pt", device=0)
    prev_time = time.time()
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            if frame_count == 0:
                print("Couldn't read any frames")
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, 1)
            continue

        frame_count += 1
        detections, _ = tracker.track_frame(frame)
        annotated = frame.copy()

        # Draw ROI zone outlines
        for zone_name, polygon in tracker.zones.items():
            cv2.polylines(annotated, [polygon], True, (0, 255, 255), 2)
            zx, zy = polygon[0]
            cv2.putText(annotated, zone_name, (int(zx), max(int(zy) - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        # Draw only vehicles inside the ROI
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = det["center"]
            label = f"ID:{det['track_id']} {det['class_name']}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)
            cv2.putText(annotated, label, (x1, max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        cv2.putText(
            annotated,
            f"ROI Vehicles: {len(detections)} | FPS: {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

        cv2.imshow("RoadGuard - Step 2: ROI Tracking", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()