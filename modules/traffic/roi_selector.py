import json
import os
import cv2
import numpy as np


class ROISelector:
    def __init__(self, video_path="data/videos/traffic.mp4", output_path="config/roi_config.json"):
        self.video_path = video_path
        self.output_path = output_path
        self.zones = {}
        self.current_points = []
        self.mouse_pos = None

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            self.mouse_pos = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.current_points.append([int(x), int(y)])
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._finish_current_zone()

    def _finish_current_zone(self):
        if len(self.current_points) >= 3:
            zone_name = f"Approach_{len(self.zones) + 1}"
            self.zones[zone_name] = self.current_points.copy()
            print(f"Saved {zone_name} with {len(self.current_points)} points.")
            self.current_points.clear()
        else:
            print("Need at least 3 points to complete a polygon.")

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {self.video_path}")

        # Skip frame 1 and read a clean frame
        cap.read()
        ret, base_frame = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError("Could not read a frame from the video.")

        h, w = base_frame.shape[:2]
        window_name = "RoadGuard - ROI Selector"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self._mouse_callback)

        print("\n--- ROI Selector Controls ---")
        print("Left Click  : Add polygon corner")
        print("Right Click : Close & save current zone (you can add multiple zones)")
        print("'u' key     : Undo last point")
        print("'r' key     : Reset all zones")
        print("'s' key     : Save to config/roi_config.json and exit")
        print("'q' key     : Quit without saving\n")

        while True:
            display = base_frame.copy()
            overlay = display.copy()

            # Draw completed zones
            for name, pts in self.zones.items():
                poly = np.array(pts, np.int32)
                cv2.fillPoly(overlay, [poly], (0, 255, 255))
                cv2.polylines(display, [poly], True, (0, 255, 255), 2)
                cx, cy = poly.mean(axis=0).astype(int)
                cv2.putText(display, name, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.addWeighted(overlay, 0.25, display, 0.75, 0, display)

            # Draw in-progress polygon
            if self.current_points:
                pts_arr = np.array(self.current_points, np.int32)
                cv2.polylines(display, [pts_arr], False, (0, 255, 0), 2)
                for pt in self.current_points:
                    cv2.circle(display, tuple(pt), 5, (0, 0, 255), -1)
                if self.mouse_pos:
                    cv2.line(display, tuple(self.current_points[-1]), self.mouse_pos, (0, 255, 0), 1)

            cv2.putText(
                display,
                f"Zones: {len(self.zones)} | L-Click: Point | R-Click: Close Zone | S: Save",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF

            if key == ord("u") and self.current_points:
                self.current_points.pop()
            elif key == ord("r"):
                self.current_points.clear()
                self.zones.clear()
                print("Cleared all zones.")
            elif key == ord("s"):
                if self.current_points:
                    self._finish_current_zone()
                if not self.zones:
                    print("No completed zones to save.")
                    continue
                os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
                data = {
                    "video_source": self.video_path,
                    "frame_width": w,
                    "frame_height": h,
                    "zones": self.zones,
                }
                with open(self.output_path, "w") as f:
                    json.dump(data, f, indent=2)
                print(f"Saved {len(self.zones)} zone(s) to {self.output_path}")
                break
            elif key == ord("q"):
                print("Exited without saving.")
                break

        cv2.destroyAllWindows()


if __name__ == "__main__":
    ROISelector().run()