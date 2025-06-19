import cv2
import numpy as np
import os
import csv

class SimpleMarkerTracker:
    def __init__(self, min_area=10, max_area=500):
        params = cv2.SimpleBlobDetector_Params()
        params.filterByArea = True
        params.minArea = min_area
        params.maxArea = max_area
        params.filterByCircularity = False
        params.filterByConvexity = False
        params.filterByInertia = False
        self.detector = cv2.SimpleBlobDetector_create(params)
        self.prev_points = None
        self.mmpp = 0.0634  # mm per pixel

    def detect_markers(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keypoints = self.detector.detect(gray)
        points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
        return points, keypoints

    def track(self, frame, frame_num=0, csv_path="twist_log.csv"):
        points, keypoints = self.detect_markers(frame)
        displacement_vectors = []
        output = frame.copy()

        if self.prev_points is not None and len(points) > 0:
            matched = []
            for p0 in self.prev_points:
                distances = np.linalg.norm(points - p0, axis=1)
                idx = np.argmin(distances)
                if distances[idx] > 50:  # skip if too far to reduce mismatches
                    continue
                p1 = points[idx]
                matched.append(p1)

                self.draw_arrow(output, p0, p1, thickness=2, scale=8.0)

                dx = (p1[0] - p0[0]) * self.mmpp
                dy = (p1[1] - p0[1]) * self.mmpp
                displacement_vectors.append((dx, dy))

            if len(matched) >= 3:
                matched = np.array(matched)
                center, avg_twist = self.estimate_twist(self.prev_points, matched)
                if center is not None:
                    cv2.circle(output, tuple(np.int32(center)), 5, (255, 255, 255), -1)
                    self.export_twist_to_csv(csv_path, frame_num, avg_twist)

                self.prev_points = matched
            else:
                self.prev_points = points
        else:
            self.prev_points = points

        for kp in keypoints:
            x, y = kp.pt
            cv2.circle(output, (int(x), int(y)), 3, (0, 0, 255), -1)

        return output, displacement_vectors

    def draw_arrow(self, img, p0, p1, thickness=2, scale=8.0):
        direction = p1 - p0
        length = np.linalg.norm(direction)
        if length < 1e-2:
            return

        direction /= length
        p1_scaled = p0 + direction * min(length * scale, 200)

        max_length = 20
        norm = min(length / max_length, 1.0)
        color = (
            int(255 * norm),          # Red = stronger
            int(255 * (1 - norm)),    # Green = weaker
            0
        )

        p0_int = tuple(map(int, p0))
        p1_int = tuple(map(int, p1_scaled))
        cv2.arrowedLine(img, p0_int, p1_int, color, thickness, tipLength=0.3)

    def estimate_twist(self, points_prev, points_now):
        if len(points_prev) != len(points_now) or len(points_prev) < 3:
            return None, 0.0

        midpoints = (points_prev + points_now) / 2
        center = np.mean(midpoints, axis=0)
        twist_strengths = []

        for p0, p1 in zip(points_prev, points_now):
            v = p1 - p0
            r = p0 - center
            twist = np.cross(r, v)
            twist_strengths.append(twist)

        avg_twist = np.mean(twist_strengths)
        return center, avg_twist

    def export_twist_to_csv(self, filepath, frame_num, twist_strength):
        header = ["Frame", "Twist Strength"]
        try:
            file_exists = os.path.exists(filepath)
            with open(filepath, 'a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(header)
                writer.writerow([frame_num, f"{twist_strength:.4f}"])
        except Exception as e:
            print(f"[ERROR] Failed to write twist CSV: {e}")
