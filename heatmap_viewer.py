import sys
import os
import numpy as np
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout
from PyQt5.QtCore import QTimer
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.colors import Normalize
from scipy.ndimage import gaussian_filter


class HeatmapViewer(QWidget):
    def __init__(self, filepath="./cache/latest_heightmap.npy"):
        super().__init__()
        self.setWindowTitle("Live Heightmap Heatmap Viewer")
        self.setMinimumSize(600, 500)
        self.filepath = filepath

        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)

        layout = QVBoxLayout()
        self.setLayout(layout)

        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        self.ax = self.figure.add_subplot(111)
        self.norm = Normalize(vmin=0, vmax=1)
        self.im = self.ax.imshow(np.zeros((64, 64)), cmap='viridis', interpolation='nearest', norm=self.norm)
        self.colorbar = self.figure.colorbar(self.im, ax=self.ax)
        self.ax.set_title("Live Heightmap Heatmap")

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_heatmap)
        self.timer.start(100)

    def create_dummy_cache(self):
        """Create a zero-filled dummy cache file to avoid missing file errors."""
        dummy_data = np.zeros((64, 64))
        np.save(self.filepath, dummy_data)
        print(f"[INFO] Dummy cache created at {self.filepath}")

    def load_heightmap(self):
        try:
            return np.load(self.filepath, allow_pickle=False)
        except ValueError as ve:
            if "pickled" in str(ve).lower():
                print("[WARNING] File appears to be pickled. Trying again with allow_pickle=True (not recommended for untrusted sources).")
                return np.load(self.filepath, allow_pickle=True)
            else:
                raise ve
        except FileNotFoundError:
            # File not found, create dummy cache and return zeros
            self.create_dummy_cache()
            return np.zeros((64, 64))
        except Exception as e:
            print(f"[ERROR] Unexpected error loading file: {e}")
            return np.zeros((64, 64))

    def update_heatmap(self):
        if os.path.exists(self.filepath):
            try:
                heightmap = self.load_heightmap()

                if heightmap.ndim == 3 and heightmap.shape[2] == 1:
                    heightmap = heightmap[:, :, 0]
                if heightmap.ndim != 2:
                    raise ValueError(f"Heightmap must be 2D, but got shape {heightmap.shape}")

                heightmap_smoothed = gaussian_filter(heightmap, sigma=1)
                self.im.set_data(heightmap_smoothed)
                self.canvas.draw()
            except Exception as e:
                print(f"[ERROR] Failed to load heightmap: {e}")
        else:
            # If file is missing, create dummy cache and display zeros heatmap
            self.create_dummy_cache()
            self.im.set_data(np.zeros((64, 64)))
            self.canvas.draw()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    viewer = HeatmapViewer()
    viewer.show()
    sys.exit(app.exec_())
