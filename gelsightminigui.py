import sys
import os
import cv2
import numpy as np
import csv
from PyQt5.QtWidgets import (QApplication, QWidget, QPushButton, QLabel, QVBoxLayout, QFileDialog,QCheckBox, QHBoxLayout, QMessageBox, QComboBox, QLineEdit)
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QImage, QPixmap
import gsdevice
import gs3drecon
import time
from SimpleMarkerTracker import SimpleMarkerTracker
from heatmap_viewer import HeatmapViewer
import socket
import struct
from threading import Thread

if getattr(sys, 'frozen', False):
    BASE_DIR = sys._MEIPASS
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Socket Receiver ( if you use remote streaming for gelsight)
class SocketReceiver:
    def __init__(self, ip='192.168.0.123', port=8485):
        self.ip = ip
        self.port = port
        self.running = False
        self.frame = None
        self.thread = None
        self.sock = None
        self.conn = None


        self.imgw = None
        self.imgh = None

    def connect(self, retries=5, delay=2):
        for i in range(retries):
            try:
                print(f"[INFO] Connecting to {self.ip}:{self.port} (attempt {i+1}/{retries})...")
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.connect((self.ip, self.port))
                self.conn = self.sock.makefile('rb')
                self.running = True
                self.thread = Thread(target=self.receive_loop, daemon=True)
                self.thread.start()
                print(f"[INFO] SocketReceiver connected to {self.ip}:{self.port}")
                return
            except Exception as e:
                print(f"[WARNING] Connection failed ({i+1}/{retries}): {e}")
                time.sleep(delay)
        print(f"[ERROR] Failed to connect to {self.ip}:{self.port} after {retries} attempts")

    def read_exactly(self, size):
        data = b''
        while len(data) < size:
            chunk = self.conn.read(size - len(data))
            if not chunk:
                raise ConnectionError("Connection lost during read")
            data += chunk
        return data

    def receive_loop(self):
        print("[INFO] Receiver loop started.")
        frame_count = 0
        start_time = time.time()

        while self.running:
            try:
                raw_size = self.read_exactly(4)
                size = struct.unpack('>L', raw_size)[0]

                data = self.read_exactly(size)

                img_array = np.frombuffer(data, dtype=np.uint8)
                frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

                if frame is not None:
                    # Resize ke 480x640 landscape jika perlu (resize hanya jika ukuran beda)
                    if frame.shape[:2] != (480, 640):
                        frame = cv2.resize(frame, (480, 640))

                    self.frame = frame

                    if self.imgw is None or self.imgh is None:
                        self.imgh, self.imgw = frame.shape[:2]
                        print(f"[INFO] Frame size: {self.imgw}x{self.imgh}")

                    # FPS counter
                    frame_count += 1
                    elapsed = time.time() - start_time
                    if elapsed >= 1.0:
                        fps = frame_count / elapsed
                        print(f"[INFO] Receiver FPS: {fps:.1f}")
                        frame_count = 0
                        start_time = time.time()
                else:
                    print("[WARNING] Failed to decode frame.")

            except Exception as e:
                print(f"[ERROR] Receiver loop crashed: {e}")
                self.running = False
                break

    def get_image(self):
        if self.frame is None:
            print("[DEBUG] No frame available yet.")
        return self.frame

    def disconnect(self):
        self.running = False
        try:
            if self.conn:
                self.conn.close()
            if self.sock:
                self.sock.close()
            print("[INFO] SocketReceiver disconnected.")
        except Exception as e:
            print(f"[WARNING] Failed to disconnect cleanly: {e}")

# Connection with Camera
class CameraHandler:
    def __init__(self):
        self.dev = None
        self.roi = None
        self.current_frame = None
        self._frame_counter = 0

    def connect_camera(self, mode="USB Camera", ip="192.168.0.123", port=8485):
        try:
            if mode == "USB Camera":
                self.dev = gsdevice.Camera("GelSight Mini")
                self.dev.connect()
                print("[INFO] USB Camera connected.")

            elif mode == "Remote Stream":
                self.dev = SocketReceiver(ip=ip, port=port)
                self.dev.connect()
                print(f"[INFO] Remote Stream connected to {ip}:{port}")
                time.sleep(1.0)  # Optional wait to stabilize stream

            else:
                raise ValueError(f"[ERROR] Unknown connection mode: {mode}")

            f0 = self.get_frame(use_roi=False)
            if f0 is None:
                raise Exception("Failed to get initial image from source.")

            self.roi = (0, 0, f0.shape[1], f0.shape[0])
            return f0

        except Exception as e:
            print(f"[ERROR] Camera connection failed: {e}")
            return None

    def get_frame(self, use_roi=True):
        if self.dev is None:
            print("Device not initialized.")
            return None
        frame = self.dev.get_image()
        if use_roi and self.roi:
            x, y, w, h = self.roi
            frame = frame[y:y + h, x:x + w]
        return frame

class ModelHandler:
    def __init__(self):
        self.nn = None
        self.vis3d = None
        self.model_loaded = False
        self.mmpp = 0.0634

    def get_heightmap(self, frame, raw=False):
        if self.nn is None:
            print("[ERROR] Neural network model is not loaded.")
            return None

        if frame is None or frame.size == 0:
            print("[WARNING] Input frame is empty or invalid.")
            return None

        try:
            height_map = self.nn.get_depthmap(frame, mask_markers=not raw)
            if height_map is None or height_map.size == 0:
                print("[WARNING] Generated height map is invalid.")
                return None
            print(
                f"[DEBUG] Height Map - "
                f"Min: {np.nanmin(height_map):.4f}, Max: {np.nanmax(height_map):.4f}, "
                f"Mean: {np.nanmean(height_map):.4f}, Std: {np.nanstd(height_map):.4f}"
            )
            return height_map
        except Exception as e:
            print(f"[ERROR] Exception occurred while generating height map: {e}")
            return None

    def load_model(self, dev, model_path = os.path.join(BASE_DIR, 'nnmini.pt'), use_gpu=False):
        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found at {model_path}")
            gpuorcpu = "cuda" if use_gpu else "cpu"
            self.nn = gs3drecon.Reconstruction3D(dev)
            self.nn.load_nn(model_path, gpuorcpu)
            self.vis3d = gs3drecon.Visualize3D(dev.imgh, dev.imgw, '', self.mmpp)
            self.model_loaded = True
            print("3D model loaded.")
        except Exception as e:
            print(f"Model load error: {e}")

    def get_depth_map(self, frame, mask_markers=False):
        if self.nn:
            try:
                return self.nn.get_depthmap(frame, mask_markers)
            except Exception as e:
                print(f"Depth map error: {e}")
        return None

# Stats Handler ( raw data x mmpp data )
class StatisticsHandler:
    def __init__(self, mmpp=0.0634):
        self.mmpp = mmpp
        self.csv_file = None
        self.raw_frame_counter = 0
        self.heightmap_frame_counter = 0

    def calculate_stats(self, data):
        if not isinstance(data, np.ndarray):
            raise ValueError("[STAT ERROR] Input data must be a NumPy array.")

        if data.size == 0:
            raise ValueError("[STAT ERROR] Input data array is empty.")

        if np.isnan(data).all():
            raise ValueError("[STAT WARNING] All data values are NaN. No valid data available for statistics.")

        # Use NaN-safe calculations and ensure the minimum is non-negative
        avg = np.nanmean(data) * self.mmpp  # Average, ignoring NaNs
        min_val = np.nanmin(data) * self.mmpp  # Minimum, ignoring NaNs
        # min_val = max(min_val, 0)  # Ensure minimum is not less than 0
        max_val = np.nanmax(data) * self.mmpp  # Maximum, ignoring NaNs
        std_val = np.nanstd(data) * self.mmpp  # Standard deviation, ignoring NaNs

        return avg, min_val, max_val, std_val

    def export_to_csv(self, frame_counter, mode, avg, min_val, max_val, std_val, csv_writer):
        if csv_writer:
            csv_writer.writerow([frame_counter, mode, f"{avg:.3f}", f"{min_val:.3f}", f"{max_val:.3f}", f"{std_val:.3f}"])

    def closeEvent(self, event):
        if self.csv_file:
            self.csv_file.close()
        event.accept()

    def export_heightmap(self, hm, filename):
        if hm is None or not isinstance(hm, np.ndarray):
            raise ValueError("[ERROR] Height map must be a valid NumPy array.")

        hm = np.nan_to_num(hm, nan=0.0)

        # hm[hm < 0] = 0 --> min point

        # Calculate the statistics
        avg = np.nanmean(hm) * self.mmpp  # Average, ignoring NaNs
        min_val = np.nanmin(hm) * self.mmpp  # Minimum, ignoring NaNs
        # min_val = max(min_val, 0)  # Ensure minimum is not less than 0
        max_val = np.nanmax(hm) * self.mmpp  # Maximum, ignoring NaNs
        std_val = np.nanstd(hm) * self.mmpp  # Standard deviation, ignoring NaNs

        # Print the statistics for logging purposes
        print(f"[INFO] Height map statistics:")
        print(f"  Average: {avg:.3f} mm")
        print(f"  Minimum: {min_val:.3f} mm")
        print(f"  Maximum: {max_val:.3f} mm")
        print(f"  Standard Deviation: {std_val:.3f} mm")

        # Save the statistics to the CSV file
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Avg (mm)", "Min (mm)", "Max (mm)", "Std (mm)"])  # CSV Header
            writer.writerow([f"{avg:.3f}", f"{min_val:.3f}", f"{max_val:.3f}", f"{std_val:.3f}"])  # Stats row

        print(f"Statistics saved to {filename}")


# GUI main component
class GelSightGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.depth_offset = 0.0  # Offset yang akan diterapkan ke depth map
        os.makedirs("./cache", exist_ok=True)
        self.setWindowTitle("GelSight Pro GUI")
        self.setGeometry(100, 100, 1200, 800)
        self.heightmap_frame_counter = 0

        self.camera_handler = CameraHandler()
        self.model_handler = ModelHandler()
        self.stats_handler = StatisticsHandler()
        self.tracker = SimpleMarkerTracker()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self.video_writer = None
        self.save_video = False
        self.use_roi = False
        self.model_loaded = False
        self.roi = None
        self.csv_file = None
        self.csv_writer = None
        self.output_dir = os.getcwd()
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.output_dir = os.path.join(os.getcwd(), f"output_{timestamp}")
        os.makedirs(self.output_dir, exist_ok=True)
        self.visualize_height_map = None

        self.mode = "2D Image"
        self.frame_counter = 0

        self.initUI()
        self.btn_mode_depth.setEnabled(False)
        self.btn_mode_height.setEnabled(False)
        self.btn_mode_raw_height.setEnabled(False)
        self.btn_export_csv.setEnabled(False)
        self.btn_export_raw_depth.setEnabled(False)
        self.btn_export_ply.setEnabled(False)

    def exit_application(self):
        print("[INFO] Exiting application...")
        if self.csv_file:
            self.csv_file.close()
        if self.video_writer:
            self.video_writer.release()
        self.timer.stop()
        self.close()

    def show_error(self, message):
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Critical)
        msg.setWindowTitle("Error")
        msg.setText(message)
        msg.exec_()

    def save_image_frame(self, frame):
        img_filename = os.path.join(self.output_dir, f"frame_{self.frame_counter:04d}.png")
        try:
            cv2.imwrite(img_filename, frame)
            print(f"[INFO] Saved image: {img_filename}")
        except Exception as e:
            print(f"[ERROR] Failed to save image: {e}")

    def __del__(self):
        if self.csv_file:
            self.csv_file.close()
        if self.video_writer:
            self.video_writer.release()

    def initUI(self):
        layout = QHBoxLayout()

        self.label = QLabel("Camera feed will appear here")
        layout.addWidget(self.label, 3)

        control_panel = QVBoxLayout()
        heatmap_path = os.path.join(BASE_DIR, "cache", "latest_heightmap.npy")
        self.heatmap_viewer = HeatmapViewer(filepath=heatmap_path)
        layout.addWidget(self.heatmap_viewer, 2)

        # === Connection Dropdown ===
        self.combo_conn_mode = QComboBox()
        self.combo_conn_mode.addItems(["USB Camera", "Remote Stream"])
        self.combo_conn_mode.setCurrentText("Remote Stream")  # Default ke Remote Stream
        self.combo_conn_mode.currentIndexChanged.connect(self.toggle_ip_port_fields)
        control_panel.addWidget(QLabel("Connection Mode:"))
        control_panel.addWidget(self.combo_conn_mode)

        # === IP input  ===
        self.input_ip = QLineEdit()
        self.input_ip.setPlaceholderText("Remote IP (e.g., 192.168.0.173)")
        self.input_ip.setText("192.168.0.173")
        control_panel.addWidget(self.input_ip)

        # === PORT Input ===
        self.input_port = QLineEdit()
        self.input_port.setPlaceholderText("Remote Port (default: 8485)")
        self.input_port.setText("8485")
        control_panel.addWidget(self.input_port)

        # === Connection Button ===
        self.btn_connect = QPushButton("Connect Camera")
        self.btn_connect.clicked.connect(self.connect_camera)
        control_panel.addWidget(self.btn_connect)

        # === Ip status ===
        self.toggle_ip_port_fields()

        # Capture Image
        self.btn_capture = QPushButton("Capture Image")
        self.btn_capture.clicked.connect(self.capture_image)
        control_panel.addWidget(self.btn_capture)

        # Live view ( First Live connection with the camera )
        self.btn_snapshot = QPushButton("Live View")
        self.btn_snapshot.clicked.connect(self.live_view_only)
        control_panel.addWidget(self.btn_snapshot)

        # ROI Checkbox
        self.checkbox_roi = QCheckBox("Use ROI")
        control_panel.addWidget(self.checkbox_roi)

        # Save Video
        self.checkbox_save = QCheckBox("Save Video")
        control_panel.addWidget(self.checkbox_save)
        self.checkbox_csv = QCheckBox("Export CSV")
        control_panel.addWidget(self.checkbox_csv)
        self.checkbox_csv.setChecked(False)

        # Initiate 3D model
        self.btn_3d = QPushButton("Start 3D Model")
        self.btn_3d.clicked.connect(self.load_model)
        control_panel.addWidget(self.btn_3d)

        # 2D Image View
        self.btn_mode_2d = QPushButton("2D Image")
        self.btn_mode_2d.clicked.connect(lambda: self.set_mode("2D Image"))
        control_panel.addWidget(self.btn_mode_2d)

        # Start 3D Depth map --> This connect also to the Open3D
        self.btn_mode_depth = QPushButton("3D Depth Map")
        self.btn_mode_depth.clicked.connect(lambda: self.set_mode("3D Depth Map"))
        control_panel.addWidget(self.btn_mode_depth)

        # Raw Data Display
        self.btn_mode_raw_height = QPushButton("Raw Height Map")
        self.btn_mode_raw_height.clicked.connect(lambda: self.set_mode("Raw Height Map"))
        control_panel.addWidget(self.btn_mode_raw_height)

        # Normalized data display
        self.btn_mode_height = QPushButton("Normalized Height Map")
        self.btn_mode_height.clicked.connect(lambda: self.set_mode("Height Map"))
        control_panel.addWidget(self.btn_mode_height)

        # EXPORT PIXEL
        self.btn_export_csv = QPushButton("Export Height Map to CSV")
        self.btn_export_csv.clicked.connect(self.export_current_heightmap)
        control_panel.addWidget(self.btn_export_csv)

        self.btn_export_raw_depth = QPushButton("Export Raw Depth Map to CSV")
        self.btn_export_raw_depth.clicked.connect(self.export_raw_depthmap)
        control_panel.addWidget(self.btn_export_raw_depth)

        # export PLY
        self.btn_export_ply = QPushButton("Export Point Cloud (PLY)")
        self.btn_export_ply.clicked.connect(self.export_current_pointcloud)
        control_panel.addWidget(self.btn_export_ply)

        self.stats_label = QLabel("Statistical Data: Avg, Min, Max, Std")
        control_panel.addWidget(self.stats_label)
        self.force_label = QLabel("Force Estimation: N/A")
        self.force_label.setStyleSheet("font-size: 14px; color: blue;")
        control_panel.addWidget(self.force_label)
        self.stats_label.setStyleSheet("font-size: 14px; color: green;")
        self.stats_label.setMinimumHeight(30)

        self.btn_tracking = QPushButton("Run Marker Tracking")
        self.btn_tracking.clicked.connect(lambda: self.set_mode("Tracking"))
        control_panel.addWidget(self.btn_tracking)

        self.btn_exit = QPushButton("Exit")
        self.btn_exit.clicked.connect(self.exit_application)
        control_panel.addWidget(self.btn_exit)
        control_panel.addStretch()
        layout.addLayout(control_panel, 1)
        self.setLayout(layout)

    def toggle_ip_port_fields(self):
        mode = self.combo_conn_mode.currentText()
        is_remote = (mode == "Remote Stream")
        self.input_ip.setEnabled(is_remote)
        self.input_port.setEnabled(is_remote)

    def estimate_force_hooke(self, displacement_m):
        raw_force = 206.35 * displacement_m
        scale_factor = 15.0
        return raw_force * scale_factor

    def export_displacement_vectors(self, vectors):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export Vectors", os.path.join(self.output_dir, "displacement_vectors.csv"), "CSV Files (*.csv)"
        )
        if filename:
            try:
                with open(filename, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["dx (mm)", "dy (mm)"])
                    for dx, dy in vectors:
                        writer.writerow([f"{dx:.4f}", f"{dy:.4f}"])
                print(f"[INFO] Exported {len(vectors)} vectors to {filename}")
            except Exception as e:
                print(f"[ERROR] Failed to export vectors: {e}")

    def set_mode(self, mode_name):
        self.mode = mode_name
        print(f"[INFO] Mode diatur ke: {self.mode}")

        # Hanya auto-open CSV di mode Height Map, Raw Height Map, atau Depth Map
        if mode_name in ["Height Map", "Raw Height Map", "3D Depth Map"]:
            if self.checkbox_csv.isChecked() and self.csv_writer is None:
                self.open_csv()

    def connect_camera(self):
        try:
            self.conn_mode = self.combo_conn_mode.currentText()
            ip = self.input_ip.text().strip()
            port = int(self.input_port.text().strip()) if self.input_port.text().strip() else 8485
            frame = self.camera_handler.connect_camera(mode=self.conn_mode, ip=ip, port=port)
            if frame is not None:
                self.show_image(frame)
            else:
                raise Exception("No frame received.")
        except Exception as e:
            print(f"[ERROR] Camera connection failed: {e}")

    def load_model(self):
        if not self.camera_handler.dev:
            print("[ERROR] Cannot load model: camera not connected.")
            return
        try:
            self.model_handler.load_model(self.camera_handler.dev)
            if self.model_handler.vis3d:
                try:
                    self.model_handler.vis3d.start()
                except Exception as e:
                    print(f"[WARNING] 3D visualizer failed to start: {e}")

            # Enable buttons after model is successfully loaded
            self.btn_mode_depth.setEnabled(True)
            self.btn_mode_height.setEnabled(True)
            self.btn_mode_raw_height.setEnabled(True)
            self.btn_export_csv.setEnabled(True)
            self.btn_export_ply.setEnabled(True)
            self.btn_export_raw_depth.setEnabled(True)

            print("[INFO] 3D model loaded, 3D modes enabled.")

        except Exception as e:
            print(f"[ERROR] Model loading failed: {e}")

    def capture_image(self):
        if hasattr(self, 'current_frame') and self.current_frame is not None:
            filename, _ = QFileDialog.getSaveFileName(self, "Save Image", "",
                                                      "PNG Files (*.png);;JPEG Files (*.jpg *.jpeg)")
            if filename:
                cv2.imwrite(filename, self.current_frame)
                print(f"Image saved to {filename}")
        else:
            print("No frame available to capture.")

    def start_video(self):
        self._start_timer_and_writer(save=True)

    def live_view_only(self):
        self._start_timer_and_writer(save=False)

    def _start_timer_and_writer(self, save=False):
        if not self.camera_handler.dev:
            print("Camera not connected.")
            return

        self.save_video = save and self.checkbox_save.isChecked()
        self.use_roi = self.checkbox_roi.isChecked()

        if self.use_roi:
            self.roi = self.camera_handler.roi
        else:
            frame = self.camera_handler.get_frame(use_roi=False)
            if frame is not None:
                self.roi = (0, 0, frame.shape[1], frame.shape[0])
            else:
                print("Cannot determine frame size.")
                return

        if self.save_video:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            self.video_writer = cv2.VideoWriter('./gelsight_output.avi', fourcc, 60,
                                                (self.roi[2], self.roi[3]))
        if self.checkbox_csv.isChecked():
            self.open_csv()

        self.timer.start(30)

    def update_frame(self):
        start_time = time.time()  # Start timing
        frame = self.camera_handler.get_frame(use_roi=self.use_roi)
        if frame is None:
            print("[WARNING] No frame received - skipping update.")
            return
        try:
            self.current_frame = frame.copy()

            # Save video frame if enabled
            if self.save_video and self.video_writer:
                self.video_writer.write(frame)
                self.save_image_frame(frame)

            # Increment frame counter and process mode
            self.frame_counter += 1

            if self.mode == "2D Image":
                self.show_image(frame)

            elif self.mode in ["3D Depth Map", "Height Map", "Raw Height Map"]:
                self.handle_model_based_modes(frame)


            if self.mode == "Tracking":
                tracked_frame, vectors = self.tracker.track(frame)
                self.show_image(tracked_frame)

                if self.checkbox_csv.isChecked():
                    self.export_displacement_vectors(vectors)

        except Exception as e:
            print(f"[ERROR] Failed to update frame: {e}")
        finally:
            elapsed_time = time.time() - start_time
            print(f"[INFO] Frame updated in {elapsed_time:.2f} seconds")

    def closeEvent(self, event):
        if self.csv_file:
            self.csv_file.close()
        if self.video_writer:
            self.video_writer.release()
        event.accept()

    def handle_model_based_modes(self, frame):
        if not self.model_handler.model_loaded:
            print("[ERROR] Model not loaded.")
            return

        if frame is None or frame.size == 0:
            print("[ERROR] Frame Empty, Stream not stable enough.")
            return

        try:
            # Pastikan frame valid
            if frame is None or frame.size == 0:
                print("[ERROR] Frame Empty, Stream not stable enough.")
                return

            model_input = frame.copy()

            # Hanya resize jika input dari Remote Stream (SocketReceiver)
            # Hanya resize jika input berasal dari Remote Stream (SocketReceiver)
            # Pastikan frame yang masuk ke model ukurannya (480, 640)
            if isinstance(self.camera_handler.dev, SocketReceiver):
                if frame.shape[:2] != (480, 640):  # (height, width)
                    print(f"[INFO] Resize remote frame dari {frame.shape[:2]} ke (480, 640)")
                    frame = cv2.resize(frame, (640, 480))  # OpenCV: (width, height)

        except Exception as e:
            print(f"[ERROR] Resize gagal sebelum kirim ke model: {e}")
            return

        # Selanjutnya, pakai model_input untuk proses model, prediksi, dll

        if self.mode == "Tracking":
            tracked_frame, vectors = self.tracker.track(frame)
            self.show_image(tracked_frame)
            print(f"[INFO] {len(vectors)} marker displacements calculated.")
            if self.checkbox_csv.isChecked():
                self.export_displacement_vectors(vectors)
            return

        # Dapatkan depth map dari model
        depth_map = self.model_handler.get_depth_map(frame)
        if depth_map is None or depth_map.size == 0:
            print("[WARNING] Depth map is invalid - skipping.")
            return

        try:
            if self.mode == "3D Depth Map":
                depth_normalized = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
                depth_colormap = cv2.applyColorMap(depth_normalized.astype(np.uint8), cv2.COLORMAP_JET)
                self.show_image(depth_colormap)

            elif self.mode in ["Height Map", "Raw Height Map"]:
                raw = self.mode == "Raw Height Map"
                height_map = self.model_handler.get_heightmap(frame, raw=raw)
                if height_map is None or height_map.size == 0:
                    print("[WARNING] Height map generation failed.")
                    return

                cache_dir = os.path.join(BASE_DIR, "cache")
                os.makedirs(cache_dir, exist_ok=True)
                np.save(os.path.join(cache_dir, "latest_heightmap.npy"), height_map)

                if not raw:
                    # Apply Gaussian blur only for non-raw height maps
                    height_processed = cv2.GaussianBlur(height_map, (11, 11), 0)
                else:
                    # Raw: use height map directly
                    height_processed = height_map

                lower = np.nanpercentile(height_processed, 5)
                upper = np.nanpercentile(height_processed, 95)
                clipped = np.clip(height_processed, lower, upper)
                normalized_map = cv2.normalize(clipped, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                colored_map = cv2.applyColorMap(normalized_map, cv2.COLORMAP_JET)
                self.show_image(colored_map)

                mode_label = "Raw Height" if raw else "Height"
                self.show_stats(height_map, mode=mode_label)

            # Update visualizer if available and depth map exists
            if self.model_handler.vis3d and depth_map is not None:
                flipped_depth = cv2.flip(depth_map, -1)
                self.model_handler.vis3d.update(flipped_depth)


        except Exception as e:
            print(f"[ERROR] Exception in model-based mode handling: {e}")

    def show_image(self, frame):
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_image = cv2.flip(rgb_image, 1)
        qt_image = QImage(rgb_image.data, rgb_image.shape[1], rgb_image.shape[0],
                          rgb_image.shape[1] * 3, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image).scaled(960, 720)
        self.label.setPixmap(pixmap)

    def open_csv(self):
        print("[DEBUG] Memanggil open_csv()...")  # Tambahan debug
        if not self.csv_file:
            file_path, _ = QFileDialog.getSaveFileName(
                self, "Save CSV", os.path.join(self.output_dir, "output.csv"), "CSV Files (*.csv)"
            )
            if file_path:
                try:
                    self.csv_file = open(file_path, 'w', newline='')
                    self.csv_writer = csv.writer(self.csv_file)
                    self.csv_writer.writerow(['Frame', 'Mode', 'Avg (mm)', 'Min (mm)', 'Max (mm)', 'Std (mm)'])
                    print(f"[INFO] CSV initialized at {file_path}")
                except Exception as e:
                    print(f"[ERROR] Failed to initialize CSV: {e}")

    def show_stats(self, data, mode):
        if data is None or data.size == 0:
            warning_msg = "[WARNING] Statistical data is invalid or empty."
            print(warning_msg)
            self.stats_label.setText(warning_msg)
            QApplication.processEvents()
            return

        try:
            data_sanitized = np.nan_to_num(data, nan=0.0)

            # Hitung statistik dasar
            avg, min_val, max_val, std_val = self.stats_handler.calculate_stats(data)

            perc_90 = np.nanpercentile(data, 90)
            perc_10 = np.nanpercentile(data, 10)
            displacement_mm = perc_90 - perc_10
            displacement_m = displacement_mm / 1000.0

            # Estimasi gaya menggunakan Hooke's Law
            estimated_force = self.estimate_force_hooke(displacement_m)

            if not hasattr(self, "prev_force"):
                self.prev_force = estimated_force
            alpha = 0.2  # semakin kecil, semakin halus
            smoothed_force = alpha * estimated_force + (1 - alpha) * self.prev_force
            self.prev_force = smoothed_force

            # Update label estimasi gaya
            self.force_label.setText(f"Force Estimation: {smoothed_force:.2f} N")

            # Debug output
            print(
                f"[FORCE] Frame {self.frame_counter} | Std: {std_val:.4f} mm | Est: {estimated_force:.3f} N | Smoothed: {smoothed_force:.3f} N")

            # Update label statistik
            stats_text = (
                f"[{mode} Stats] Frame {self.frame_counter} | "
                f"Avg: {avg:.3f} mm | Min: {min_val:.3f} mm | "
                f"Max: {max_val:.3f} mm | Std: {std_val:.3f} mm"
            )
            print(stats_text)
            self.stats_label.setText(stats_text)

            QApplication.processEvents()

            # Optional: ekspor CSV
            if self.csv_writer is None and self.checkbox_csv.isChecked():
                self.open_csv()

            if self.csv_writer:
                self.stats_handler.export_to_csv(
                    self.frame_counter, mode, avg, min_val, max_val, std_val, self.csv_writer
                )
                print("Statistik telah diekspor ke CSV.")
            else:
                print("CSV writer masih None setelah open_csv(). Melewati ekspor.")


        except Exception as e:
            error_msg = f"[ERROR] Gagal menampilkan statistik: {e}"
            print(error_msg)
            self.stats_label.setText("[ERROR] Gagal menghitung statistik.")
            QApplication.processEvents()

    def save_snapshot(self):
            frame = self.camera_handler.get_frame(use_roi=self.use_roi)
            if frame is None:
                return
            filename = f"snapshot_{self.mode.replace(' ', '_')}_{self.frame_counter}.png"
            filepath = os.path.join(self.output_dir, filename)
            if self.mode == "2D Image":
                cv2.imwrite(filepath, frame)


            elif self.model_handler.nn:
                depth_map = self.model_handler.get_depth_map(frame)

                if depth_map is not None and depth_map.size != 0:
                    try:
                        print(f"[DEBUG] Depth Map Min: {np.min(depth_map):.4f}, Max: {np.max(depth_map):.4f}")
                        # Normalize and apply color map
                        normalized = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
                        img = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_JET)
                        cv2.imwrite(filepath, img)
                        print(f"[INFO] Depth map snapshot saved to: {filepath}")
                    except Exception as e:
                        print(f"[ERROR] Failed to process or save depth map image: {e}")
                else:
                    print("[WARNING] Depth map is None or empty. Snapshot not saved.")

    def _append_stat_to_csv(self, path, frame_number, mode, avg, min_val, max_val, std_val):
        try:
            file_exists = os.path.isfile(path)
            with open(path, 'a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(['Frame', 'Mode', 'Avg (mm)', 'Min (mm)', 'Max (mm)', 'Std (mm)'])
                writer.writerow(
                    [frame_number, mode, f"{avg:.3f}", f"{min_val:.3f}", f"{max_val:.3f}", f"{std_val:.3f}"])
            print(f"Height map exported to CSV: {path}")
        except Exception as e:
            print("Failed to write to CSV: {e}")

    def export_current_heightmap(self):
        frame = self.camera_handler.get_frame(use_roi=self.use_roi)
        if frame is None or self.model_handler.nn is None:
            print("[ERROR] Frame atau model tidak tersedia. Tidak bisa ekspor height map.")
            return

        try:
            height_map = self.model_handler.get_heightmap(frame, raw=False)
            if height_map is None or height_map.size == 0:
                print("[WARNING] Failed to load height map.")
                return

            # Process the height_map
            height_map = np.nan_to_num(height_map, nan=0.0)
            mmpp = getattr(self.model_handler, "mmpp", 1.0)

            avg = np.mean(height_map) * mmpp
            min_val = np.min(height_map) * mmpp
            max_val = np.max(height_map) * mmpp
            std_val = np.std(height_map) * mmpp

            # Temporary frame counter value
            frame_number = self.heightmap_frame_counter + 1

            # Export stats to CSV
            csv_path = os.path.join(self.output_dir, "heightmap_export.csv")
            self._append_stat_to_csv(csv_path, frame_number, "Height", avg, min_val, max_val, std_val)

            # Increment the counter only after successful operation
            self.heightmap_frame_counter += 1

        except Exception as e:
            print(f"[ERROR] failed to export height map: {e}")

    def export_current_pointcloud(self):
            frame = self.camera_handler.get_frame(use_roi=self.use_roi)
            if frame is None:
                print("[ERROR] No frame available from the camera.")
                return

            if self.model_handler.nn is None:
                print("[ERROR] 3D model is not loaded. Cannot export point cloud.")
                return

            try:
                # Get the depth map from the current frame
                depth_map = self.model_handler.get_depth_map(frame)
                if depth_map is None or depth_map.size == 0:
                    print("[ERROR] Depth map is invalid. Skipping point cloud export.")
                    return

                # Open a dialog to save the PLY file
                ply_path, _ = QFileDialog.getSaveFileName(
                    self, "Save Point Cloud", os.path.join(self.output_dir, "pointcloud.ply"), "PLY Files (*.ply)"
                )
                if ply_path:
                    # Export the point cloud using the neural network handler
                    self.model_handler.nn.export_ply(depth_map, ply_path, self.model_handler.mmpp)
                    print(f"[INFO] Point cloud has been saved to: {ply_path}")
                else:
                    print("[INFO] Point cloud export canceled.")

            except Exception as e:
                print(f"[ERROR] Failed to export point cloud: {e}")

    def export_raw_depthmap(self):
        frame = self.camera_handler.get_frame(use_roi=self.use_roi)
        if frame is None or self.model_handler.nn is None:
            print("[ERROR] Frame or model not available. Cannot export raw depth map.")
            return

        try:
            # Get raw depth map
            depth_map = self.model_handler.get_depth_map(frame)
            if depth_map is not None:
                depth_map = np.nan_to_num(depth_map, nan=0)
                # depth_map[depth_map < 0] = 0
                # Open a dialog to save the CSV file
                filename, _ = QFileDialog.getSaveFileName(
                    self,
                    "Save Raw Depth Map CSV",
                    os.path.join(self.output_dir, "raw_depthmap.csv"),
                    "CSV Files (*.csv)"
                )

                if filename:
                    np.savetxt(filename, depth_map, delimiter=",", fmt="%.6f")
                    print(f"[INFO] Raw depth map exported to: {filename}")

        except Exception as e:
            print(f"[ERROR] Failed to export raw depth map: {e}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = GelSightGUI()
    window.show()
    sys.exit(app.exec_())