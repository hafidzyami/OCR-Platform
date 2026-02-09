# PP-OCRv5 Mobile Deployment Guide for Android & iOS

## Complete On-Device OCR Implementation using ONNX Runtime

This guide provides a comprehensive implementation for deploying PaddleOCR v5 Mobile models on Android (Kotlin) and iOS (Swift) for scanning Indonesian "Kartu Keluarga" (Family Card) documents.

---

## Table of Contents

1. [Model Selection & Download](#1-model-selection--download)
2. [ONNX Conversion](#2-onnx-conversion)
3. [Preprocessing Specifications](#3-preprocessing-specifications)
4. [Android Implementation](#4-android-implementation)
5. [iOS Implementation](#5-ios-implementation)
6. [Table Row/Column Sorting](#6-table-rowcolumn-sorting)
7. [Performance Optimization](#7-performance-optimization)

---

## 1. Model Selection & Download

### PP-OCRv5 Mobile Models

| Model | Purpose | Size | Input Shape |
|-------|---------|------|-------------|
| PP-OCRv5_mobile_det | Text Detection (DBNet) | ~3 MB | Dynamic (resize_long=960) |
| PP-OCRv5_mobile_rec | Text Recognition (SVTR) | ~14 MB | [B, 3, 32, 320] |

### Download Links

**From HuggingFace (Default):**
- Detection: https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det
- Recognition: https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec

**Using PaddleOCR CLI:**
```bash
# Install PaddleOCR
pip install paddleocr paddlepaddle

# Download and export models
paddleocr text_detection --model_name PP-OCRv5_mobile_det --save_dir ./models/det
paddleocr text_recognition --model_name PP-OCRv5_mobile_rec --save_dir ./models/rec
```

**Direct Download via Python:**
```python
from paddleocr import TextDetection, TextRecognition

# This downloads and caches the models
det_model = TextDetection(model_name="PP-OCRv5_mobile_det")
rec_model = TextRecognition(model_name="PP-OCRv5_mobile_rec")

# Models are cached in ~/.paddlex/
```

---

## 2. ONNX Conversion

### Prerequisites

```bash
pip install paddle2onnx>=1.2.0 onnx>=1.14.0 onnxruntime>=1.16.0
```

### Export to Inference Format First

```bash
# Clone PaddleOCR
git clone https://github.com/PaddlePaddle/PaddleOCR.git
cd PaddleOCR

# Export Detection Model
python tools/export_model.py \
    -c configs/det/PP-OCRv5/PP-OCRv5_mobile_det.yml \
    -o Global.pretrained_model=./pretrain_models/PP-OCRv5_mobile_det \
    Global.save_inference_dir=./inference/PP-OCRv5_mobile_det

# Export Recognition Model
python tools/export_model.py \
    -c configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml \
    -o Global.pretrained_model=./pretrain_models/PP-OCRv5_mobile_rec \
    Global.save_inference_dir=./inference/PP-OCRv5_mobile_rec
```

### Convert to ONNX

```bash
# Convert Detection Model
paddle2onnx \
    --model_dir ./inference/PP-OCRv5_mobile_det \
    --model_filename inference.pdmodel \
    --params_filename inference.pdiparams \
    --save_file ./onnx_models/PP-OCRv5_mobile_det.onnx \
    --opset_version 17 \
    --enable_onnx_checker True

# Convert Recognition Model
paddle2onnx \
    --model_dir ./inference/PP-OCRv5_mobile_rec \
    --model_filename inference.pdmodel \
    --params_filename inference.pdiparams \
    --save_file ./onnx_models/PP-OCRv5_mobile_rec.onnx \
    --opset_version 17 \
    --enable_onnx_checker True
```

### Verify ONNX Models

```python
import onnx
import onnxruntime as ort

# Verify detection model
det_model = onnx.load("./onnx_models/PP-OCRv5_mobile_det.onnx")
onnx.checker.check_model(det_model)
print("Detection model inputs:", [i.name for i in det_model.graph.input])
print("Detection model outputs:", [o.name for o in det_model.graph.output])

# Verify recognition model
rec_model = onnx.load("./onnx_models/PP-OCRv5_mobile_rec.onnx")
onnx.checker.check_model(rec_model)
print("Recognition model inputs:", [i.name for i in rec_model.graph.input])
print("Recognition model outputs:", [o.name for o in rec_model.graph.output])
```

---

## 3. Preprocessing Specifications

### PP-OCRv5 vs PP-OCRv4 Differences

| Parameter | PP-OCRv4 | PP-OCRv5 |
|-----------|----------|----------|
| **Mean** | [0.485, 0.456, 0.406] | [0.485, 0.456, 0.406] |
| **Std** | [0.229, 0.224, 0.225] | [0.229, 0.224, 0.225] |
| **Scale** | 1/255 | 1/255 |
| **Color Format** | BGR | BGR |
| **Det Resize** | Fixed 960x960 | Dynamic (resize_long=960) |
| **Rec Input** | [3, 32, 320] | [3, 32, 320] |

**Key Difference:** PP-OCRv5 uses **dynamic input shapes** for detection, which maintains aspect ratio for better accuracy on documents like Kartu Keluarga.

### Normalization Formula

```
normalized = ((pixel / 255.0) - mean) / std
```

For each channel (BGR):
- B: ((B/255) - 0.406) / 0.225
- G: ((G/255) - 0.456) / 0.224
- R: ((R/255) - 0.485) / 0.229

### Detection Post-Processing (DBNet)

```
Parameters:
- thresh: 0.3          # Binary threshold
- box_thresh: 0.6      # Box confidence threshold
- unclip_ratio: 1.5    # Polygon expansion ratio
- max_candidates: 1000 # Maximum text regions
```

---

## 4. Android Implementation

See `android/app/src/main/kotlin/com/example/ocrapp/` for complete implementation:

- `OCRModelExecutor.kt` - Main ONNX Runtime wrapper
- `ImagePreprocessor.kt` - Image preprocessing utilities
- `DBNetPostProcessor.kt` - Detection post-processing
- `TextRecognizer.kt` - Recognition with CTC decoding
- `TableSorter.kt` - Row/Column sorting for tables

### Gradle Dependencies

```gradle
dependencies {
    implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.16.3'
    implementation 'org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3'
}
```

---

## 5. iOS Implementation

See `ios/OCRApp/Sources/` for complete implementation:

- `OCRService.swift` - Main OCR service
- `ImagePreprocessor.swift` - Image preprocessing
- `DBNetPostProcessor.swift` - Detection post-processing
- `TextRecognizer.swift` - Recognition decoding
- `TableSorter.swift` - Table structure extraction

### CocoaPods / SPM

```ruby
# Podfile
pod 'onnxruntime-objc', '~> 1.16.0'
```

```swift
// Package.swift
.package(url: "https://github.com/microsoft/onnxruntime-swift-package-manager", from: "1.16.0")
```

---

## 6. Table Row/Column Sorting

The Kartu Keluarga document contains structured table data. The algorithm:

1. **Group by Y-coordinate** - Texts with similar Y positions belong to the same row
2. **Sort by X-coordinate** - Within each row, sort left to right
3. **Apply tolerance** - Use adaptive threshold based on text height

See implementation in `TableSorter.kt` (Android) and `TableSorter.swift` (iOS).

---

## 7. Performance Optimization

### Session Reuse
- Create `OrtSession` once during app initialization
- Reuse across multiple inference calls
- Dispose only when app closes

### Memory Management
- Use `OrtEnvironment` singleton
- Pre-allocate input tensors when possible
- Release tensors immediately after use

### Quantization (Optional)
PP-OCRv5 mobile models support INT8 quantization:
```bash
python -m onnxruntime.quantization.quantize \
    --input ./PP-OCRv5_mobile_det.onnx \
    --output ./PP-OCRv5_mobile_det_int8.onnx \
    --quant_mode dynamic
```

---

## Sources

- [PaddleOCR GitHub](https://github.com/PaddlePaddle/PaddleOCR)
- [PP-OCRv5 Documentation](https://paddlepaddle.github.io/PaddleOCR/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5.html)
- [HuggingFace PP-OCRv5 Models](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec)
- [Paddle2ONNX Guide](https://github.com/PaddlePaddle/Paddle2ONNX)
- [ONNX Runtime Mobile](https://onnxruntime.ai/docs/tutorials/mobile/)
