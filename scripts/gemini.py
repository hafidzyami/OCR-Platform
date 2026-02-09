#!/usr/bin/env python3
import argparse
import numpy as np
import cv2
from pathlib import Path
import time
import math

try:
    import onnxruntime as ort
except ImportError:
    print("Install onnxruntime: pip install onnxruntime")
    exit(1)

# ==========================================
# KONFIGURASI KHUSUS MODEL AXERA-TECH (PP-OCRv5)
# ==========================================

# 1. PARAMETER DETEKSI (DBNet)
# Model ini mengharapkan input BGR (bukan RGB) dengan mean/std pixel (0-255)
DET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
DET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)
DET_INPUT_SIZE = 960  # Fixed input size
DET_THRESH = 0.3
DET_BOX_THRESH = 0.6
DET_UNCLIP_RATIO = 1.5

# 2. PARAMETER REKOGNISI (SVTR)
# Model ini mengharapkan normalisasi sederhana -1 s.d 1
REC_IMAGE_HEIGHT = 48
REC_IMAGE_WIDTH = 320
REC_MEAN = 0.5
REC_STD = 0.5

def load_vocabulary(vocab_path: str) -> list:
    """Load vocabulary file sesuai format PP-OCR."""
    # Format list: ["blank", ...karakter..., " "]
    vocab = ["blank"] 
    with open(vocab_path, 'r', encoding='utf-8') as f:
        for line in f:
            char = line.strip('\n').strip('\r\n')
            # Kita masukkan semua karakter, termasuk yang kosong jika ada
            if char:
                vocab.append(char)
    vocab.append(" ")
    return vocab

def preprocess_for_detection(image: np.ndarray) -> tuple:
    """Resize dan normalisasi gambar untuk deteksi teks."""
    orig_h, orig_w = image.shape[:2]

    # 1. Resize ke 960x960 (Tanpa mempertahankan aspek rasio untuk input model)
    # Model DBNet ini dilatih dengan fixed size
    resized = cv2.resize(image, (DET_INPUT_SIZE, DET_INPUT_SIZE))

    # 2. Normalisasi (BGR)
    resized = resized.astype(np.float32)
    resized = (resized - DET_MEAN) / DET_STD

    # 3. Transpose HWC -> CHW
    resized = resized.transpose(2, 0, 1)

    # 4. Tambah batch dimension
    resized = np.expand_dims(resized, axis=0)

    # Hitung rasio scale untuk mengembalikan koordinat nanti
    scale_h = DET_INPUT_SIZE / orig_h
    scale_w = DET_INPUT_SIZE / orig_w

    return resized, (scale_h, scale_w)

def preprocess_for_recognition(image: np.ndarray) -> np.ndarray:
    """Crop dan normalisasi potongan gambar teks."""
    h, w = image.shape[:2]

    # 1. Resize dengan mempertahankan aspect ratio
    aspect_ratio = w / h
    if int(REC_IMAGE_HEIGHT * aspect_ratio) > REC_IMAGE_WIDTH:
        target_w = REC_IMAGE_WIDTH
    else:
        target_w = int(math.ceil(REC_IMAGE_HEIGHT * aspect_ratio))
    
    resized = cv2.resize(image, (target_w, REC_IMAGE_HEIGHT))

    # 2. Normalisasi (-1 to 1)
    resized = resized.astype(np.float32)
    resized = resized / 255.0
    resized = (resized - REC_MEAN) / REC_STD

    # 3. Transpose HWC -> CHW
    resized = resized.transpose(2, 0, 1)

    # 4. Padding jika lebar kurang dari 320
    if target_w < REC_IMAGE_WIDTH:
        padding = np.zeros((3, REC_IMAGE_HEIGHT, REC_IMAGE_WIDTH), dtype=np.float32)
        padding[:, :, :target_w] = resized
        final_input = padding
    else:
        final_input = resized

    return np.expand_dims(final_input, axis=0)

def postprocess_detection(output: np.ndarray, original_shape: tuple, scale: tuple) -> list:
    """Mengubah heatmap menjadi kotak koordinat."""
    scale_h, scale_w = scale
    
    # Ambil heatmap dari output (Index 0)
    prob_map = output[0, 0]

    # Thresholding
    binary = (prob_map > DET_THRESH).astype(np.uint8) * 255

    # Cari kontur
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for contour in contours:
        # Dapatkan kotak pembatas minimal
        box_points = cv2.minAreaRect(contour)
        box = cv2.boxPoints(box_points)
        box = box.astype(int)
        
        # Hitung luas & score
        w = box_points[1][0]
        h = box_points[1][1]
        if min(w, h) < 3: continue

        # Unclip (memperbesar kotak sedikit)
        poly = box.reshape((-1, 2))
        
        # Scale balik ke ukuran asli
        final_box = []
        for point in poly:
            px = int(point[0] / scale_w)
            py = int(point[1] / scale_h)
            
            # Clip agar tidak keluar gambar
            px = max(0, min(px, original_shape[1]))
            py = max(0, min(py, original_shape[0]))
            final_box.append([px, py])
            
        # Urutkan titik: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah
        final_box = np.array(final_box)
        
        # Hitung bounding box sederhana [xmin, ymin, xmax, ymax] untuk crop
        x_min = np.min(final_box[:, 0])
        y_min = np.min(final_box[:, 1])
        x_max = np.max(final_box[:, 0])
        y_max = np.max(final_box[:, 1])

        boxes.append({
            'box': [x_min, y_min, x_max, y_max],
            'score': 0.9 # Simplified score
        })

    # Urutkan kotak dari atas ke bawah
    boxes.sort(key=lambda x: x['box'][1])
    return boxes

def decode_recognition(output: np.ndarray, vocabulary: list) -> str:
    """Menerjemahkan angka output model menjadi teks."""
    # Output shape: [1, 40, 6625] (Batch, Seq, Vocab)
    probs = output[0]
    preds_idx = np.argmax(probs, axis=1)

    chars = []
    prev_idx = 0 # Index 0 adalah 'blank' untuk CTC
    
    for idx in preds_idx:
        if idx != 0 and idx != prev_idx:
            # Pastikan index ada di vocabulary
            if idx < len(vocabulary):
                chars.append(vocabulary[idx])
        prev_idx = idx

    return ''.join(chars)

def run_ocr(image_path, det_path, rec_path, vocab_path):
    print(f"Loading Models...")
    try:
        det_sess = ort.InferenceSession(det_path, providers=['CPUExecutionProvider'])
        rec_sess = ort.InferenceSession(rec_path, providers=['CPUExecutionProvider'])
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    vocab = load_vocabulary(vocab_path)
    print(f"Vocabulary loaded: {len(vocab)} chars")

    img = cv2.imread(image_path)
    if img is None:
        print("Image not found!")
        return

    # 1. Detection
    print("Running Detection...")
    det_input, scale = preprocess_for_detection(img)
    det_out = det_sess.run(None, {det_sess.get_inputs()[0].name: det_input})[0]
    
    boxes = postprocess_detection(det_out, img.shape, scale)
    print(f"Found {len(boxes)} text boxes.")

    # 2. Recognition
    print("Running Recognition...")
    results = []
    
    output_img = img.copy()
    
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = b['box']
        
        # Crop dan tambah margin sedikit
        h_crop = y2 - y1
        crop_img = img[y1:y2, x1:x2]
        
        if crop_img.size == 0: continue

        rec_input = preprocess_for_recognition(crop_img)
        rec_out = rec_sess.run(None, {rec_sess.get_inputs()[0].name: rec_input})[0]
        
        text = decode_recognition(rec_out, vocab)
        
        if len(text.strip()) > 0:
            print(f"Box {i}: {text}")
            results.append((text, (x1, y1, x2, y2)))
            
            # Gambar kotak
            cv2.rectangle(output_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(output_img, text, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

    save_path = "result_ocr.jpg"
    cv2.imwrite(save_path, output_img)
    return results
    print(f"\nSelesai! Hasil disimpan di {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--det", default="./onnx_models/det_mobile.onnx")
    parser.add_argument("--rec", default="./onnx_models/rec_mobile.onnx")
    parser.add_argument("--vocab", default="./onnx_models/ppocrv5_dict.txt")
    args = parser.parse_args()

    run_ocr(args.image, args.det, args.rec, args.vocab)