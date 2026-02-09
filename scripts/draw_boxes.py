import cv2
import numpy as np
import re
from gemini import run_ocr

def is_anchor(text):
    # Cek angka 1, 2, 3...
    if text.isdigit() and len(text) <= 2: return True
    if len(text) <= 3 and text.replace('.', '').isdigit(): return True
    return False

def is_nik(text):
    # Cek angka panjang > 10 digit (bersihkan dulu huruf l/I/O)
    clean = text.replace('l', '1').replace('I', '1').replace('O', '0').replace('o', '0')
    digits = re.sub(r'[^0-9]', '', clean)
    return len(digits) >= 12

def draw_visual_boxes(image_path, raw_results, output_path):
    # 1. Load Gambar
    image = cv2.imread(image_path)
    if image is None:
        print("Gagal load gambar.")
        return

    print(f"Menggambar {len(raw_results)} kotak...")

    for item in raw_results:
        # Normalisasi Format (Handle Tuple atau Dict)
        if isinstance(item, dict):
            text = item['text']
            box = item['box']
        else:
            text = item[0]
            box = item[1]

        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

        # --- LOGIKA WARNA ---
        # Default: HIJAU (Teks Biasa)
        color = (0, 255, 0) 
        thickness = 2
        label_tag = ""

        if is_anchor(text) and x1 < 200: # Harus di kiri
            # MERAH: Anchor (Nomor Baris)
            color = (0, 0, 255) 
            thickness = 3
            label_tag = "[NO]"
        elif is_nik(text):
            # BIRU: NIK
            color = (255, 0, 0)
            thickness = 2
            label_tag = "[NIK]"

        # 2. Gambar Kotak
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        # 3. Tulis Teks di atas kotak (dengan background biar terbaca)
        label = f"{label_tag} {text}"
        
        # Hitung ukuran teks
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # Gambar background label (Hitam)
        cv2.rectangle(image, (x1, y1 - 20), (x1 + w, y1), color, -1)
        
        # Tulis teks (Putih/Hitam tergantung background)
        text_color = (255, 255, 255) if color != (0,255,0) else (0,0,0)
        cv2.putText(image, label, (x1, y1 - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)

    # 4. Simpan
    cv2.imwrite(output_path, image)
    print(f"SUKSES! Gambar disimpan di: {output_path}")

if __name__ == "__main__":
    img_path = "kartukeluarga.jpeg" # Ganti nama file gambarmu
    
    # Run OCR
    print("Sedang scan OCR...")
    results = run_ocr(
        img_path, 
        "./onnx_models/det_mobile.onnx", 
        "./onnx_models/rec_mobile.onnx", 
        "./onnx_models/ppocrv5_dict.txt"
    )

    if results:
        draw_visual_boxes(img_path, results, "kk_result_boxed.jpg")
    else:
        print("OCR tidak menemukan teks.")