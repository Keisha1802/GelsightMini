import socket
import struct
import cv2
import numpy as np

# Alamat dan port server (sesuaikan dengan sender)
host = ''         # Kosong artinya terima dari semua alamat
port = 8485       # Port harus sama dengan sender

# Buat socket dan bind ke alamat
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind((host, port))
server_socket.listen(1)
print(f"[INFO] Menunggu koneksi di port {port}...")

conn, addr = server_socket.accept()
print(f"[INFO] Terhubung dari: {addr}")
conn_file = conn.makefile('rb')

try:
    while True:
        # Baca panjang data (4 byte)
        raw_size = conn_file.read(4)
        if not raw_size:
            break
        size = struct.unpack('>L', raw_size)[0]

        # Baca data gambar JPEG sebanyak 'size'
        data = b''
        while len(data) < size:
            packet = conn_file.read(size - len(data))
            if not packet:
                break
            data += packet

        # Decode JPEG menjadi frame
        np_data = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(np_data, cv2.IMREAD_COLOR)

        # Tampilkan frame
        if frame is not None:
            cv2.imshow("Receiver View", frame)

        # Tekan 'q' untuk keluar
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"[ERROR] {e}")

finally:
    conn_file.close()
    conn.close()
    server_socket.close()
    cv2.destroyAllWindows()
    print("[INFO] Koneksi ditutup")
