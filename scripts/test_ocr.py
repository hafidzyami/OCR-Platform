#!/usr/bin/env python3
"""
PP-OCRv5 Mobile ONNX Test Script

Tests the detection and recognition models on a sample image.

Usage:
    pip install onnxruntime opencv-python numpy pillow
    python test_ocr.py --image path/to/image.jpg
    python test_ocr.py --camera  # Use webcam
"""

import argparse
import numpy as np
import cv2
from pathlib import Path
import time

try:
    import onnxruntime as ort
except ImportError:
    print("Install onnxruntime: pip install onnxruntime")
    exit(1)


# PP-OCRv5 Preprocessing Constants (AXERA-TECH model)
# DETECTION uses ImageNet-like normalization
DET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
DET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)

# RECOGNITION uses simple -1 to 1 normalization: (x/255 - 0.5) / 0.5
REC_SCALE = 1.0 / 255.0
REC_MEAN = 0.5
REC_STD = 0.5

# Detection parameters
DET_THRESH = 0.3
DET_BOX_THRESH = 0.6
DET_UNCLIP_RATIO = 1.5

# Recognition parameters (from model: [1, 3, 48, 320])
REC_IMAGE_HEIGHT = 48
REC_IMAGE_WIDTH = 320

# Detection parameters (from model: [1, 3, 960, 960])
DET_INPUT_SIZE = 960


def load_vocabulary(vocab_path: str) -> list:
    """Load vocabulary file with correct CTC tokens."""
    # PP-OCRv5 vocabulary structure (from infer_onnx.py):
    # dict_character = ["blank"] + character_str + [" "]
    vocab = ["blank"]  # Index 0: blank token for CTC
    with open(vocab_path, 'r', encoding='utf-8') as f:
        for line in f:
            char = line.strip('\n').strip('\r\n')
            if char:
                vocab.append(char)
    vocab.append(" ")  # Space character at end
    return vocab


def preprocess_for_detection(image: np.ndarray) -> tuple:
    """Preprocess image for detection model (fixed 960x960 input)."""
    orig_h, orig_w = image.shape[:2]

    # Resize to 960x960 (model expects fixed size)
    resized = cv2.resize(image, (DET_INPUT_SIZE, DET_INPUT_SIZE))

    # Normalize with detection-specific mean/std (BGR order, no RGB conversion)
    resized = resized.astype(np.float32)
    resized = (resized - DET_MEAN) / DET_STD

    # HWC to CHW
    resized = resized.transpose(2, 0, 1)

    # Add batch dimension
    resized = np.expand_dims(resized, axis=0)

    # Scale factors for mapping back to original coordinates
    scale_h = DET_INPUT_SIZE / orig_h
    scale_w = DET_INPUT_SIZE / orig_w

    return resized, (scale_h, scale_w)


def preprocess_for_recognition(image: np.ndarray) -> np.ndarray:
    """Preprocess cropped text region for recognition."""
    h, w = image.shape[:2]

    # Resize to height=48, maintain aspect ratio
    aspect_ratio = w / h
    if int(REC_IMAGE_HEIGHT * aspect_ratio) > REC_IMAGE_WIDTH:
        target_w = REC_IMAGE_WIDTH
    else:
        target_w = int(np.ceil(REC_IMAGE_HEIGHT * aspect_ratio))

    resized = cv2.resize(image, (target_w, REC_IMAGE_HEIGHT))

    # Normalize: (x/255 - 0.5) / 0.5 = range -1 to 1 (BGR, no RGB conversion)
    resized = resized.astype(np.float32)
    resized = resized.transpose(2, 0, 1) / 255.0
    resized = (resized - REC_MEAN) / REC_STD

    # Pad to fixed width
    padding = np.zeros((3, REC_IMAGE_HEIGHT, REC_IMAGE_WIDTH), dtype=np.float32)
    padding[:, :, :target_w] = resized

    # Add batch dimension
    return np.expand_dims(padding, axis=0)


def postprocess_detection(output: np.ndarray, original_shape: tuple, scale: float) -> list:
    """Simple DBNet post-processing to get bounding boxes."""
    # Output shape: [1, 1, H, W]
    prob_map = output[0, 0]

    # Threshold
    binary = (prob_map > DET_THRESH).astype(np.uint8) * 255

    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for contour in contours:
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)

        # Filter small boxes
        if w < 5 or h < 5:
            continue

        # Calculate score
        mask = np.zeros_like(prob_map)
        cv2.drawContours(mask, [contour], -1, 1, -1)
        score = (prob_map * mask).sum() / mask.sum() if mask.sum() > 0 else 0

        if score < DET_BOX_THRESH:
            continue

        # Expand box slightly (unclip)
        expand = int(min(w, h) * 0.1)
        x = max(0, x - expand)
        y = max(0, y - expand)
        w = w + 2 * expand
        h = h + 2 * expand

        # Scale back to original image
        x = int(x / scale)
        y = int(y / scale)
        w = int(w / scale)
        h = int(h / scale)

        # Clip to image bounds
        x = max(0, min(x, original_shape[1]))
        y = max(0, min(y, original_shape[0]))
        w = min(w, original_shape[1] - x)
        h = min(h, original_shape[0] - y)

        boxes.append({
            'box': [x, y, x + w, y + h],
            'score': float(score)
        })

    # Sort by y, then x (top to bottom, left to right)
    boxes.sort(key=lambda b: (b['box'][1], b['box'][0]))

    return boxes


def decode_recognition(output: np.ndarray, vocabulary: list) -> str:
    """CTC greedy decoding."""
    # Output shape: [1, seq_len, vocab_size]
    probs = output[0]

    # Greedy decode
    indices = np.argmax(probs, axis=1)

    # Remove duplicates and blanks
    result = []
    prev_idx = 0  # Blank
    for idx in indices:
        if idx != 0 and idx != prev_idx:
            if idx < len(vocabulary):
                result.append(vocabulary[idx])
        prev_idx = idx

    return ''.join(result)


def run_ocr(image_path: str, det_model_path: str, rec_model_path: str, vocab_path: str):
    """Run complete OCR pipeline on an image."""

    print(f"\nLoading models...")

    # Load models
    det_session = ort.InferenceSession(det_model_path, providers=['CPUExecutionProvider'])
    rec_session = ort.InferenceSession(rec_model_path, providers=['CPUExecutionProvider'])

    # Load vocabulary
    vocabulary = load_vocabulary(vocab_path)
    print(f"Vocabulary size: {len(vocabulary)} characters")

    # Load image
    print(f"\nLoading image: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return

    original_shape = image.shape[:2]
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")

    # Detection
    print("\n--- Text Detection ---")
    start_time = time.time()

    det_input, scale = preprocess_for_detection(image)
    det_input_name = det_session.get_inputs()[0].name
    det_output = det_session.run(None, {det_input_name: det_input})[0]

    boxes = postprocess_detection(det_output, original_shape, scale)

    det_time = time.time() - start_time
    print(f"Detection time: {det_time:.3f}s")
    print(f"Found {len(boxes)} text regions")

    # Recognition
    print("\n--- Text Recognition ---")
    results = []

    for i, box_info in enumerate(boxes):
        x1, y1, x2, y2 = box_info['box']

        # Crop text region
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        # Preprocess
        rec_input = preprocess_for_recognition(crop)

        # Run recognition
        rec_input_name = rec_session.get_inputs()[0].name
        rec_output = rec_session.run(None, {rec_input_name: rec_input})[0]

        # Decode
        text = decode_recognition(rec_output, vocabulary)

        if text.strip():
            results.append({
                'text': text,
                'box': box_info['box'],
                'score': box_info['score']
            })
            print(f"  [{i+1}] {text}")

    # Draw results on image
    output_image = image.copy()
    for result in results:
        x1, y1, x2, y2 = result['box']
        cv2.rectangle(output_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(output_image, result['text'][:20], (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Save result
    output_path = Path(image_path).stem + "_ocr_result.jpg"
    cv2.imwrite(output_path, output_image)
    print(f"\nResult saved to: {output_path}")

    # Show result
    cv2.imshow("OCR Result", output_image)
    print("\nPress any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return results


def test_with_camera(det_model_path: str, rec_model_path: str, vocab_path: str):
    """Test OCR with webcam."""
    print("\nLoading models...")

    det_session = ort.InferenceSession(det_model_path, providers=['CPUExecutionProvider'])
    rec_session = ort.InferenceSession(rec_model_path, providers=['CPUExecutionProvider'])
    vocabulary = load_vocabulary(vocab_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    print("Press 'q' to quit, 'space' to capture and OCR")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Camera - Press SPACE to OCR", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            print("\nProcessing...")

            # Detection
            det_input, scale = preprocess_for_detection(frame)
            det_output = det_session.run(None, {det_session.get_inputs()[0].name: det_input})[0]
            boxes = postprocess_detection(det_output, frame.shape[:2], scale)

            # Recognition
            result_frame = frame.copy()
            for box_info in boxes:
                x1, y1, x2, y2 = box_info['box']
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                rec_input = preprocess_for_recognition(crop)
                rec_output = rec_session.run(None, {rec_session.get_inputs()[0].name: rec_input})[0]
                text = decode_recognition(rec_output, vocabulary)

                if text.strip():
                    cv2.rectangle(result_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(result_frame, text[:20], (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    print(f"  {text}")

            cv2.imshow("OCR Result", result_frame)

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Test PP-OCRv5 ONNX models")
    parser.add_argument("--image", type=str, help="Path to test image")
    parser.add_argument("--camera", action="store_true", help="Use webcam")
    parser.add_argument("--det_model", type=str,
                        default="./onnx_models/det_mobile.onnx",
                        help="Detection model path")
    parser.add_argument("--rec_model", type=str,
                        default="./onnx_models/rec_mobile.onnx",
                        help="Recognition model path")
    parser.add_argument("--vocab", type=str,
                        default="./onnx_models/ppocrv5_dict.txt",
                        help="Vocabulary file path")

    args = parser.parse_args()

    # Check files exist
    if not Path(args.det_model).exists():
        print(f"Error: Detection model not found: {args.det_model}")
        return
    if not Path(args.rec_model).exists():
        print(f"Error: Recognition model not found: {args.rec_model}")
        return
    if not Path(args.vocab).exists():
        print(f"Error: Vocabulary not found: {args.vocab}")
        return

    print("=" * 50)
    print("PP-OCRv5 Mobile ONNX Test")
    print("=" * 50)

    if args.camera:
        test_with_camera(args.det_model, args.rec_model, args.vocab)
    elif args.image:
        run_ocr(args.image, args.det_model, args.rec_model, args.vocab)
    else:
        # Create a simple test image with text
        print("\nNo image specified. Creating test image...")

        test_img = np.ones((200, 400, 3), dtype=np.uint8) * 255
        cv2.putText(test_img, "Hello World", (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        cv2.putText(test_img, "OCR Test 123", (50, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)

        test_path = "test_image.jpg"
        cv2.imwrite(test_path, test_img)
        print(f"Created: {test_path}")

        run_ocr(test_path, args.det_model, args.rec_model, args.vocab)


if __name__ == "__main__":
    main()
