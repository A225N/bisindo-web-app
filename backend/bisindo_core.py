import os
import sys
import mediapipe as mp

# Dipasang sebelum TensorFlow di-import: pakai CPU saja (sama seperti notebook)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
from scipy.signal import find_peaks, savgol_filter


# ============================== KONSTANTA ==============================
# Urutan kelas = sorted() dari nama folder dataset (sama dengan notebook)
CLASSES = [
    "AKU", "APA", "BAGAIMANA", "BELAJAR", "BERANGKAT", "DATANG", "DIA", "DIMANA",
    "INGAT", "KAMU", "KAPAN", "KITA", "MAKAN", "MENGAPA", "MEREKA", "SIAPA",
]

SEQUENCE_LENGTH = 20
MAX_PROCESS_WIDTH = 640

pose_idx = [0, 11, 12, 13, 14, 15, 16] # face, left shoulder, right shoulder, left elbow, right elbow, left wrist, right wrist
pose_dim = len(pose_idx) * 2
hand_dim = 21 * 2 * 2 + 1

base_dim = pose_dim + 2 * hand_dim

head_dim = 5                   # per frame: valid, qy_top, ring, touch_top, touch_low
head_sum_dim = 2               # per klip: max touch_top, max touch_low
head_start = base_dim

landmark_dim = base_dim + head_dim + 1 + head_sum_dim   # +1 kolom ketukan

left_flag_pos = pose_dim + hand_dim - 1
right_flag_pos = base_dim - 1          # BUKAN landmark_dim - 1, nanti menunjuk kolom ketukan

tap_prominence = 0.3                   # satuan lebar bahu, tuning di data
tap_scale = 4.0                        # supaya nilai fitur kira-kira 0..1

tap_rel_prominence = 0.08   # puncak dihitung jika >= 8% dari puncak terbesar (tuning, lihat sel diagnostik)
tap_min_abs = 0.05          # lantai absolut agar noise datar tidak ikut

shoulder_vis_threshold = 0.3
max_process_width = 640

ear_vis_threshold = 0.5
wrist_vis_threshold = 0.3
head_rx_scale = 1.15           # setengah lebar kepala = jarak telinga / 2 * ini
head_ry_scale = 1.45           # tinggi elips relatif ke rx (1.0 = lingkaran murni)
head_cy_shift = 0.0            # geser pusat vertikal (satuan rx, negatif = naik)
head_smooth = 0.5              # EMA, makin besar makin halus tapi lag
touch_tol = 0.25               # toleransi "menyentuh" di luar elips (satuan jari-jari)
top_zone = -0.45               # q_y < ini  = dahi / ubun-ubun
low_zone = 0.30                # q_y > ini  = hidung / mulut / dagu / bawah


# ============================== UTILITAS ==============================
def resource_path(relative_path):
    """Path file yang bekerja saat dijalankan biasa maupun sebagai .exe (PyInstaller)."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, relative_path)


# ============================== LANDMARK (dari notebook) ==============================
def new_holistic():
    return mp.solutions.holistic.Holistic(static_image_mode = False, model_complexity = 1, smooth_landmarks = True, min_detection_confidence = 0.5, min_tracking_confidence = 0.5)


def lm_xy(landmark_list, idx = None, aspect = 1.0):
    pts = landmark_list.landmark
    if idx is not None:
        pts = [pts[i] for i in idx]
    return np.array([[p.x * aspect, p.y] for p in pts], dtype = np.float32)


def hand_vector(hand_landmarks, center, scale, aspect = 1.0):
    if hand_landmarks is None:
        return np.zeros(hand_dim, dtype = np.float32)

    xy = lm_xy(hand_landmarks, aspect = aspect)
    body = (xy - center) / scale
    rel = xy - xy[0]
    extent = np.abs(rel).max()
    if extent > 1e-6:
        rel = rel / extent
    return np.concatenate([body.flatten(), rel.flatten(), [1.0]]).astype(np.float32)


def update_head(results, prev, aspect):
    # elips kepala dari telinga pose, dihaluskan EMA, fallback ke frame sebelumnya
    if results.pose_landmarks is None:
        return prev

    lm = results.pose_landmarks.landmark
    if lm[7].visibility < ear_vis_threshold or lm[8].visibility < ear_vis_threshold:
        return prev

    ears = lm_xy(results.pose_landmarks, [7, 8], aspect)
    ear_dist = float(np.linalg.norm(ears[0] - ears[1]))
    if ear_dist < 1e-3:
        return prev

    rx = ear_dist / 2.0 * head_rx_scale
    ry = rx * head_ry_scale
    c = ears.mean(axis = 0) + np.array([0.0, head_cy_shift * rx], dtype = np.float32)
    new = np.array([c[0], c[1], rx, ry], dtype = np.float32)

    if prev is None:
        return new
    return head_smooth * prev + (1.0 - head_smooth) * new


def head_features(results, head, aspect):
    # [valid, qy_top, ring, touch_top, touch_low]; q = koordinat dalam satuan elips kepala
    out = np.zeros(head_dim, dtype = np.float32)
    if head is None:
        return out

    center, radius = head[:2], head[2:4]

    hands = []
    for hand in (results.left_hand_landmarks, results.right_hand_landmarks):
        if hand is not None:
            hands.append(lm_xy(hand, aspect = aspect))

    if not hands and results.pose_landmarks is not None:      # fallback: wrist pose
        lm = results.pose_landmarks.landmark
        wrists = lm_xy(results.pose_landmarks, [15, 16], aspect)
        hands = [wrists[i:i + 1] for i, j in enumerate([15, 16]) if lm[j].visibility > wrist_vis_threshold]

    if not hands:
        return out

    qs = [(pts - center) / radius for pts in hands]
    q = min(qs, key = lambda a: np.linalg.norm(a, axis = 1).min())   # tangan terdekat ke kepala

    d = np.linalg.norm(q, axis = 1) - 1.0                  # <0 di dalam elips, >0 di luar
    near = np.exp(-0.5 * (np.maximum(d, 0.0) / touch_tol) ** 2)

    top_mask = q[:, 1] < top_zone
    low_mask = q[:, 1] > low_zone

    out[0] = 1.0
    out[1] = np.clip(q[:, 1].min(), -2.0, 2.0) / 2.0       # titik tertinggi tangan: -1 puncak kepala, 0 setinggi telinga
    out[2] = np.clip(np.abs(d).min(), 0.0, 2.0) / 2.0      # jarak ke garis elips
    out[3] = near[top_mask].max() if top_mask.any() else 0.0
    out[4] = near[low_mask].max() if low_mask.any() else 0.0
    return out


def results_to_vector(results, last_state, aspect = 1.0, head_aspect = 1.0):
    center, scale, pose_vec, head = last_state if last_state is not None else (None, None, None, None)

    if results.pose_landmarks is not None:
        lm = results.pose_landmarks.landmark
        if lm[11].visibility > shoulder_vis_threshold and lm[12].visibility > shoulder_vis_threshold:
            pts = lm_xy(results.pose_landmarks, pose_idx, aspect)
            l_shoulder, r_shoulder = pts[1], pts[2]
            new_scale = float(np.linalg.norm(l_shoulder - r_shoulder))
            if new_scale > 1e-3:
                scale = new_scale
                center = (l_shoulder + r_shoulder) / 2.0
                pose_vec = ((pts - center) / scale).flatten().astype(np.float32)

    head = update_head(results, head, head_aspect)

    if center is None:
        return None, None

    last_state = (center, scale, pose_vec, head)
    left = hand_vector(results.left_hand_landmarks, center, scale, aspect)
    right = hand_vector(results.right_hand_landmarks, center, scale, aspect)
    head_vec = head_features(results, head, head_aspect)

    return np.concatenate([pose_vec, left, right, head_vec]).astype(np.float32), last_state


def select_indices(vectors, sequence = SEQUENCE_LENGTH):
    valid = [i for i, v in enumerate(vectors) if v is not None]
    if not valid:
        return None

    # tinggi tangan tertinggi per frame (y lebih kecil = lebih tinggi)
    # pose_vec: index 10,11 = wrist kiri (x,y), 12,13 = wrist kanan (x,y)
    h = np.array([min(vectors[i][11], vectors[i][13]) for i in valid])

    k = max(3, len(h) // 10)
    rest = max(np.median(h[:k]), np.median(h[-k:]))   # posisi tangan istirahat
    top = h.min()                                     # posisi tertinggi

    if rest - top > 0.3:                              # ada gerakan terangkat yang jelas
        thr = rest - 0.35 * (rest - top)
        raised = [valid[j] for j in range(len(valid)) if h[j] < thr]
        span = raised
        pad = 2                                       # sisakan sedikit awal/akhir gerakan
        start = max(valid[0], span[0] - pad)
        end = min(valid[-1], span[-1] + pad)
    else:
        # fallback: cara lama (berdasarkan deteksi tangan)
        active = [i for i in valid
                  if vectors[i][left_flag_pos] == 1.0 or vectors[i][right_flag_pos] == 1.0]
        span = active if active else valid
        start, end = span[0], span[-1]

    return np.linspace(start, end, sequence).round().astype(int).tolist()
    

def forward_fill(vectors, indices):
    picked = []

    for i in indices:
        v = vectors[i]

        if v is None:
            j = i

            while j >= 0 and vectors[j] is None:
                j -= 1

            if j < 0:
                j = i

                while j < len(vectors) and vectors[j] is None:
                    j += 1

            v = vectors[j]
        picked.append(v)
    return np.stack(picked)


def count_taps(vectors, start, end):
    seg = forward_fill(vectors, list(range(start, end + 1)))
    y = seg[:, [11, 13]].mean(axis=1)          # y wrist kiri & kanan (sudah dinormalisasi bahu)
    if len(y) < 7:
        return 0
    y = savgol_filter(y, 7, 2)
    peaks, _ = find_peaks(-y, prominence=tap_prominence, distance=3)
    return len(peaks)


def landmark_sequence(vectors, indices):
    seq = forward_fill(vectors, indices)
    taps = count_taps(vectors, indices[0], indices[-1]) / tap_scale

    head_cols = seq[:, head_start:head_start + head_dim]
    head_sum = np.array([head_cols[:, 3].max(), head_cols[:, 4].max()], dtype = np.float32)

    return np.hstack([
        seq,
        np.full((len(seq), 1), taps, np.float32),
        np.tile(head_sum, (len(seq), 1)),
    ])


# ============================== DARI FRAME KAMERA KE FITUR ==============================
def process_frame(frame_bgr, holistic, last_state):
    height, width = frame_bgr.shape[:2]
    proc = frame_bgr

    if width > MAX_PROCESS_WIDTH:
        proc = cv2.resize(frame_bgr, (MAX_PROCESS_WIDTH, int(height * MAX_PROCESS_WIDTH / width)))

    results = holistic.process(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
    vector, last_state = results_to_vector(results, last_state)
    return vector, last_state


def frames_to_landmarks(frames_bgr):
    """
    Daftar frame BGR hasil rekaman -> array (SEQUENCE_LENGTH, 185),
    atau None kalau pose tubuh tidak terdeteksi sama sekali.
    Frame diproses berurutan satu per satu, sama seperti read_and_detect di notebook.
    """
    if len(frames_bgr) == 0:
        return None

    vectors = []
    last_state = None

    with new_holistic() as holistic:
        for frame in frames_bgr:
            vector, last_state = process_frame(frame, holistic, last_state)
            vectors.append(vector)

    indices = select_indices(vectors, SEQUENCE_LENGTH)
    if indices is None:
        return None

    return landmark_sequence(vectors, indices)


# ============================== MODEL ==============================
def load_classifier(model_path):
    from tensorflow.keras.models import load_model  # import berat, dilakukan saat dibutuhkan

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")

    model = load_model(model_path, compile=False)

    expected_dim = model.input_shape[-1]
    if expected_dim != landmark_dim:
        raise ValueError(
            f"Model mengharapkan {expected_dim} fitur per frame, kode ini menghasilkan {landmark_dim}. "
            f"Kemungkinan file .h5 berasal dari versi notebook yang berbeda."
        )

    num_outputs = model.output_shape[-1]
    if num_outputs != len(CLASSES):
        raise ValueError(f"Model punya {num_outputs} kelas, daftar CLASSES berisi {len(CLASSES)}.")

    return model


def predict_top3(model, landmark_seq):
    """Mengembalikan [(kata, probabilitas 0..1), ...] tiga teratas."""
    probs = model.predict(landmark_seq[None], verbose=0)[0]
    order = np.argsort(-probs)[:3]

    result = []
    for i in order:
        result.append((CLASSES[int(i)], float(probs[i])))
    return result