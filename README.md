# PP-OCRv5 Mobile On-Device OCR

Complete implementation for deploying PaddleOCR v5 Mobile models on Android (Kotlin) and iOS (Swift) using ONNX Runtime. Optimized for scanning Indonesian Kartu Keluarga (Family Card) documents.

## Project Structure

```
PlatformOCR/
├── PP-OCRv5_DEPLOYMENT_GUIDE.md    # Comprehensive deployment guide
├── README.md                        # This file
│
├── android/
│   └── app/
│       ├── build.gradle.kts        # Gradle config with ONNX Runtime
│       └── src/main/
│           ├── assets/             # Place .onnx and .txt files here
│           └── kotlin/com/example/ocrapp/
│               ├── OCRModelExecutor.kt      # Main ONNX executor
│               ├── DBNetPostProcessor.kt    # Detection post-processing
│               ├── TextRecognizer.kt        # CTC decoding
│               ├── TableSorter.kt           # Row/column sorting
│               └── MainActivity.kt          # Usage example
│
├── ios/
│   ├── Podfile                     # CocoaPods config
│   └── OCRApp/Sources/
│       ├── OCRService.swift              # Main ONNX service
│       ├── DBNetPostProcessor.swift      # Detection post-processing
│       ├── TextRecognitionDecoder.swift  # CTC decoding
│       ├── TableSorter.swift             # Row/column sorting
│       ├── DocumentScanner.swift         # Vision framework integration
│       └── KartuKeluargaScanner.swift    # Complete example
│
├── models/                         # Place converted ONNX models here
│
└── scripts/
    ├── convert_models.py           # Model conversion script
    └── verify_preprocessing.py     # Preprocessing verification
```

## Quick Start

### 1. Convert Models

```bash
cd scripts
pip install paddleocr paddlepaddle paddle2onnx onnx onnxruntime

python convert_models.py --output_dir ../models
```

This will generate:
- `PP-OCRv5_mobile_det.onnx` (~3 MB)
- `PP-OCRv5_mobile_rec.onnx` (~14 MB)
- `ppocr_keys_v1.txt` (vocabulary)

### 2. Android Setup

1. Copy models to `android/app/src/main/assets/`:
   ```
   PP-OCRv5_mobile_det.onnx
   PP-OCRv5_mobile_rec.onnx
   ppocr_keys_v1.txt
   ```

2. Add to `build.gradle.kts`:
   ```kotlin
   implementation("com.microsoft.onnxruntime:onnxruntime-android:1.16.3")
   ```

3. Usage:
   ```kotlin
   val executor = OCRModelExecutor(context)
   executor.initialize()

   val results = executor.processImage(bitmap)
   results.forEach { println("${it.text} at row ${it.rowIndex}") }

   executor.close()
   ```

### 3. iOS Setup

1. Add models to Xcode project bundle

2. Install ONNX Runtime:
   ```bash
   cd ios && pod install
   ```

3. Usage:
   ```swift
   let scanner = try KartuKeluargaScanner()
   let data = try await scanner.scan(image: capturedImage)

   print("No. KK: \(data.noKK)")
   print("Family members: \(data.familyMembers.count)")
   ```

## Preprocessing Specifications

PP-OCRv5 uses ImageNet normalization:

| Parameter | Value |
|-----------|-------|
| Mean (RGB) | [0.485, 0.456, 0.406] |
| Std (RGB) | [0.229, 0.224, 0.225] |
| Scale | 1/255 |
| Detection resize | Dynamic (resize_long=960) |
| Recognition input | [3, 32, 320] |

## Table Sorting Algorithm

For structured documents like Kartu Keluarga:

```
1. Group texts by Y-coordinate (tolerance = 0.5 × avg_text_height)
2. Sort each row by X-coordinate (left to right)
3. Assign row/column indices
4. Match known field labels to extract key-value pairs
```

## Performance Tips

1. **Session Reuse**: Create ONNX sessions once and reuse
2. **NNAPI/CoreML**: Enable hardware acceleration on supported devices
3. **Background Processing**: Run OCR on background threads
4. **Quantization**: Use INT8 models for 2-4x smaller size

## Model Sizes

| Model | FP32 | INT8 |
|-------|------|------|
| Detection | ~3 MB | ~1 MB |
| Recognition | ~14 MB | ~4 MB |
| Vocabulary | ~230 KB | - |

## License

- PaddleOCR models: Apache 2.0
- ONNX Runtime: MIT
- This implementation: MIT

## References

- [PaddleOCR GitHub](https://github.com/PaddlePaddle/PaddleOCR)
- [PP-OCRv5 Documentation](https://paddlepaddle.github.io/PaddleOCR/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5.html)
- [ONNX Runtime Mobile](https://onnxruntime.ai/docs/tutorials/mobile/)
- [HuggingFace PP-OCRv5 Models](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec)
