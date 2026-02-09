import Foundation
import UIKit
import Vision
import CoreML
import Accelerate

// MARK: - ONNX Runtime Import
// Note: Import onnxruntime-objc via CocoaPods or SPM
// pod 'onnxruntime-objc', '~> 1.16.0'
import onnxruntime_objc

/// PP-OCRv5 Mobile OCR Service for iOS
///
/// This class provides on-device text detection and recognition using
/// ONNX Runtime with PP-OCRv5 mobile models.
///
/// Usage:
/// ```swift
/// let ocrService = try OCRService()
/// let results = try await ocrService.processImage(image)
/// ```
@available(iOS 14.0, *)
public final class OCRService {

    // MARK: - Constants

    /// PP-OCRv5 Normalization parameters (ImageNet statistics)
    private static let mean: [Float] = [0.485, 0.456, 0.406] // RGB
    private static let std: [Float] = [0.229, 0.224, 0.225]  // RGB
    private static let scale: Float = 1.0 / 255.0

    /// Detection parameters (model input: [1, 3, 960, 960] fixed)
    private static let detInputSize: Int = 960
    private static let detThresh: Float = 0.3
    private static let detBoxThresh: Float = 0.6
    private static let detUnclipRatio: Float = 1.5

    /// Recognition parameters (model input: [1, 3, 48, 320])
    private static let recImageHeight: Int = 48
    private static let recImageWidth: Int = 320

    // MARK: - Properties

    /// ONNX Runtime environment (reused)
    private let ortEnv: ORTEnv

    /// Detection session (reused)
    private let detSession: ORTSession

    /// Recognition session (reused)
    private let recSession: ORTSession

    /// Vocabulary for text recognition
    private let vocabulary: [String]

    /// Post-processors
    private let dbNetPostProcessor: DBNetPostProcessor
    private let textRecognizer: TextRecognitionDecoder
    private let tableSorter: TableSorter

    // MARK: - Initialization

    /// Initialize the OCR service with bundled models.
    ///
    /// - Throws: `OCRError` if models cannot be loaded
    public init() throws {
        // Create ONNX Runtime environment
        ortEnv = try ORTEnv(loggingLevel: .warning)

        // Configure session options
        let sessionOptions = try ORTSessionOptions()
        try sessionOptions.setIntraOpNumThreads(4)
        try sessionOptions.setGraphOptimizationLevel(.all)

        // Enable CoreML execution provider for Apple Neural Engine
        try sessionOptions.appendCoreMLExecutionProvider(with: .init())

        // Load detection model (from AXERA-TECH/PPOCR_v5)
        guard let detModelPath = Bundle.main.path(forResource: "det_mobile", ofType: "onnx") else {
            throw OCRError.modelNotFound("det_mobile.onnx")
        }
        detSession = try ORTSession(env: ortEnv, modelPath: detModelPath, sessionOptions: sessionOptions)

        // Load recognition model
        guard let recModelPath = Bundle.main.path(forResource: "rec_mobile", ofType: "onnx") else {
            throw OCRError.modelNotFound("rec_mobile.onnx")
        }
        recSession = try ORTSession(env: ortEnv, modelPath: recModelPath, sessionOptions: sessionOptions)

        // Load vocabulary
        vocabulary = try Self.loadVocabulary()

        // Initialize post-processors
        dbNetPostProcessor = DBNetPostProcessor(
            thresh: Self.detThresh,
            boxThresh: Self.detBoxThresh,
            unclipRatio: Self.detUnclipRatio
        )
        textRecognizer = TextRecognitionDecoder(vocabulary: vocabulary)
        tableSorter = TableSorter()
    }

    // MARK: - Public Methods

    /// Process an image and return OCR results.
    ///
    /// - Parameter image: Input UIImage (should be the cropped Kartu Keluarga)
    /// - Returns: Array of OCR results sorted by table structure
    public func processImage(_ image: UIImage) async throws -> [OCRResult] {
        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let results = try self.processImageSync(image)
                    continuation.resume(returning: results)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Synchronous image processing (call from background thread).
    private func processImageSync(_ image: UIImage) throws -> [OCRResult] {
        guard let cgImage = image.cgImage else {
            throw OCRError.invalidImage
        }

        // Step 1: Text Detection
        let detections = try detectText(cgImage: cgImage)

        guard !detections.isEmpty else {
            return []
        }

        // Step 2: Text Recognition for each detected region
        var ocrResults: [OCRResult] = []

        for box in detections {
            // Crop text region
            guard let croppedImage = cropTextRegion(cgImage: cgImage, box: box) else {
                continue
            }

            // Recognize text
            let text = try recognizeText(cgImage: croppedImage)

            if !text.trimmingCharacters(in: .whitespaces).isEmpty {
                ocrResults.append(OCRResult(
                    text: text,
                    boundingBox: box,
                    confidence: box.confidence
                ))
            }
        }

        // Step 3: Sort results into table rows and columns
        return tableSorter.sortIntoTable(ocrResults)
    }

    // MARK: - Text Detection

    /// Detect text regions in the image using PP-OCRv5 detection model.
    private func detectText(cgImage: CGImage) throws -> [TextBox] {
        let originalWidth = cgImage.width
        let originalHeight = cgImage.height

        // Resize maintaining aspect ratio
        let (resizedImage, scale) = resizeForDetection(cgImage: cgImage)

        // Preprocess to tensor
        let inputTensor = try preprocessForDetection(cgImage: resizedImage)

        // Get input name
        let inputNames = try detSession.inputNames()
        guard let inputName = inputNames.first else {
            throw OCRError.invalidModel
        }

        // Run inference
        let outputs = try detSession.run(
            withInputs: [inputName: inputTensor],
            outputNames: nil,
            runOptions: nil
        )

        // Get output tensor
        guard let outputTensor = outputs.first?.value else {
            throw OCRError.inferenceError
        }

        let outputData = try outputTensor.tensorData()
        let outputShape = try outputTensor.tensorTypeAndShapeInfo().shape

        // Post-process DBNet output
        let boxes = try dbNetPostProcessor.process(
            outputData: outputData,
            outputHeight: Int(truncating: outputShape[2]),
            outputWidth: Int(truncating: outputShape[3]),
            originalWidth: originalWidth,
            originalHeight: originalHeight,
            scale: scale
        )

        return boxes
    }

    // MARK: - Text Recognition

    /// Recognize text from a cropped text region.
    private func recognizeText(cgImage: CGImage) throws -> String {
        // Resize for recognition
        let resizedImage = resizeForRecognition(cgImage: cgImage)

        // Preprocess to tensor
        let inputTensor = try preprocessForRecognition(cgImage: resizedImage)

        // Get input name
        let inputNames = try recSession.inputNames()
        guard let inputName = inputNames.first else {
            throw OCRError.invalidModel
        }

        // Run inference
        let outputs = try recSession.run(
            withInputs: [inputName: inputTensor],
            outputNames: nil,
            runOptions: nil
        )

        // Get output tensor
        guard let outputTensor = outputs.first?.value else {
            throw OCRError.inferenceError
        }

        let outputData = try outputTensor.tensorData()
        let outputShape = try outputTensor.tensorTypeAndShapeInfo().shape

        // Decode using CTC
        return textRecognizer.decode(
            outputData: outputData,
            seqLen: Int(truncating: outputShape[1]),
            vocabSize: Int(truncating: outputShape[2])
        )
    }

    // MARK: - Image Preprocessing

    /// Resize image for detection while maintaining aspect ratio.
    private func resizeForDetection(cgImage: CGImage) -> (CGImage, Float) {
        let width = cgImage.width
        let height = cgImage.height
        let maxSide = max(width, height)

        let scale: Float
        let newWidth: Int
        let newHeight: Int

        if maxSide <= Self.detResizeLong {
            scale = 1.0
            newWidth = ((width + 31) / 32) * 32
            newHeight = ((height + 31) / 32) * 32
        } else {
            scale = Float(Self.detResizeLong) / Float(maxSide)
            let scaledWidth = Int(Float(width) * scale)
            let scaledHeight = Int(Float(height) * scale)
            newWidth = ((scaledWidth + 31) / 32) * 32
            newHeight = ((scaledHeight + 31) / 32) * 32
        }

        let resized = resizeCGImage(cgImage, to: CGSize(width: newWidth, height: newHeight))
        return (resized ?? cgImage, scale)
    }

    /// Resize image for recognition to [32, 320].
    private func resizeForRecognition(cgImage: CGImage) -> CGImage {
        let aspectRatio = Float(cgImage.width) / Float(cgImage.height)
        let targetWidth = min(Self.recImageWidth, Int(Float(Self.recImageHeight) * aspectRatio))

        let resized = resizeCGImage(cgImage, to: CGSize(width: targetWidth, height: Self.recImageHeight))

        // Pad to fixed width if necessary
        if targetWidth < Self.recImageWidth {
            return padCGImage(resized ?? cgImage, to: CGSize(width: Self.recImageWidth, height: Self.recImageHeight))
        }

        return resized ?? cgImage
    }

    /// Preprocess CGImage for detection model.
    private func preprocessForDetection(cgImage: CGImage) throws -> ORTValue {
        let width = cgImage.width
        let height = cgImage.height

        // Get pixel data
        guard let pixelData = getPixelData(from: cgImage) else {
            throw OCRError.preprocessingError
        }

        // Create float buffer for [1, 3, H, W] in CHW format
        var floatBuffer = [Float](repeating: 0, count: 3 * height * width)

        // Convert to CHW format with normalization (RGB order)
        for c in 0..<3 {
            for y in 0..<height {
                for x in 0..<width {
                    let pixelIndex = (y * width + x) * 4

                    // RGBA pixel data
                    let channelValue: UInt8
                    switch c {
                    case 0: channelValue = pixelData[pixelIndex]     // R
                    case 1: channelValue = pixelData[pixelIndex + 1] // G
                    case 2: channelValue = pixelData[pixelIndex + 2] // B
                    default: channelValue = 0
                    }

                    // Normalize: ((pixel / 255) - mean) / std
                    let normalized = ((Float(channelValue) * Self.scale) - Self.mean[c]) / Self.std[c]
                    floatBuffer[c * height * width + y * width + x] = normalized
                }
            }
        }

        // Create ONNX tensor
        let shape: [NSNumber] = [1, 3, NSNumber(value: height), NSNumber(value: width)]
        let tensorData = Data(bytes: &floatBuffer, count: floatBuffer.count * MemoryLayout<Float>.size)

        return try ORTValue(
            tensorData: NSMutableData(data: tensorData),
            elementType: .float,
            shape: shape
        )
    }

    /// Preprocess CGImage for recognition model.
    private func preprocessForRecognition(cgImage: CGImage) throws -> ORTValue {
        let width = cgImage.width
        let height = cgImage.height

        guard let pixelData = getPixelData(from: cgImage) else {
            throw OCRError.preprocessingError
        }

        var floatBuffer = [Float](repeating: 0, count: 3 * height * width)

        for c in 0..<3 {
            for y in 0..<height {
                for x in 0..<width {
                    let pixelIndex = (y * width + x) * 4

                    let channelValue: UInt8
                    switch c {
                    case 0: channelValue = pixelData[pixelIndex]
                    case 1: channelValue = pixelData[pixelIndex + 1]
                    case 2: channelValue = pixelData[pixelIndex + 2]
                    default: channelValue = 0
                    }

                    let normalized = ((Float(channelValue) * Self.scale) - Self.mean[c]) / Self.std[c]
                    floatBuffer[c * height * width + y * width + x] = normalized
                }
            }
        }

        let shape: [NSNumber] = [1, 3, NSNumber(value: height), NSNumber(value: width)]
        let tensorData = Data(bytes: &floatBuffer, count: floatBuffer.count * MemoryLayout<Float>.size)

        return try ORTValue(
            tensorData: NSMutableData(data: tensorData),
            elementType: .float,
            shape: shape
        )
    }

    // MARK: - Helper Methods

    /// Crop text region from image.
    private func cropTextRegion(cgImage: CGImage, box: TextBox) -> CGImage? {
        let rect = box.toRect(imageWidth: cgImage.width, imageHeight: cgImage.height)

        let x = max(0, Int(rect.minX))
        let y = max(0, Int(rect.minY))
        let width = min(cgImage.width - x, Int(rect.width))
        let height = min(cgImage.height - y, Int(rect.height))

        guard width > 0, height > 0 else { return nil }

        let cropRect = CGRect(x: x, y: y, width: width, height: height)
        return cgImage.cropping(to: cropRect)
    }

    /// Resize CGImage to specified size.
    private func resizeCGImage(_ image: CGImage, to size: CGSize) -> CGImage? {
        let context = CGContext(
            data: nil,
            width: Int(size.width),
            height: Int(size.height),
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        )

        context?.interpolationQuality = .high
        context?.draw(image, in: CGRect(origin: .zero, size: size))

        return context?.makeImage()
    }

    /// Pad CGImage to specified size (adds black padding on the right).
    private func padCGImage(_ image: CGImage, to size: CGSize) -> CGImage {
        guard let context = CGContext(
            data: nil,
            width: Int(size.width),
            height: Int(size.height),
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else {
            return image
        }

        // Fill with black
        context.setFillColor(UIColor.black.cgColor)
        context.fill(CGRect(origin: .zero, size: size))

        // Draw original image
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))

        return context.makeImage() ?? image
    }

    /// Get pixel data from CGImage.
    private func getPixelData(from cgImage: CGImage) -> [UInt8]? {
        let width = cgImage.width
        let height = cgImage.height
        let bytesPerRow = width * 4

        var pixelData = [UInt8](repeating: 0, count: bytesPerRow * height)

        guard let context = CGContext(
            data: &pixelData,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else {
            return nil
        }

        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        return pixelData
    }

    /// Load vocabulary file.
    private static func loadVocabulary() throws -> [String] {
        guard let vocabPath = Bundle.main.path(forResource: "ppocrv5_dict", ofType: "txt") else {
            throw OCRError.vocabularyNotFound
        }

        let content = try String(contentsOfFile: vocabPath, encoding: .utf8)
        var vocab = [" "] // Blank token at index 0 for CTC
        vocab.append(contentsOf: content.components(separatedBy: .newlines).filter { !$0.isEmpty })

        return vocab
    }
}

// MARK: - Error Types

public enum OCRError: Error, LocalizedError {
    case modelNotFound(String)
    case vocabularyNotFound
    case invalidImage
    case invalidModel
    case preprocessingError
    case inferenceError

    public var errorDescription: String? {
        switch self {
        case .modelNotFound(let name):
            return "Model file not found: \(name)"
        case .vocabularyNotFound:
            return "Vocabulary file not found"
        case .invalidImage:
            return "Invalid input image"
        case .invalidModel:
            return "Invalid ONNX model structure"
        case .preprocessingError:
            return "Failed to preprocess image"
        case .inferenceError:
            return "Inference failed"
        }
    }
}

// MARK: - Data Types

/// Detected text region with bounding box.
public struct TextBox {
    public let points: [(Float, Float)] // 4 corner points
    public let confidence: Float

    public init(points: [(Float, Float)], confidence: Float) {
        self.points = points
        self.confidence = confidence
    }

    /// Convert to CGRect.
    public func toRect(imageWidth: Int, imageHeight: Int) -> CGRect {
        let xs = points.map { $0.0 }
        let ys = points.map { $0.1 }

        let minX = xs.min() ?? 0
        let maxX = xs.max() ?? Float(imageWidth)
        let minY = ys.min() ?? 0
        let maxY = ys.max() ?? Float(imageHeight)

        return CGRect(
            x: CGFloat(minX),
            y: CGFloat(minY),
            width: CGFloat(maxX - minX),
            height: CGFloat(maxY - minY)
        )
    }

    /// Center Y coordinate for row grouping.
    public func centerY() -> Float {
        return points.map { $0.1 }.reduce(0, +) / Float(points.count)
    }

    /// Center X coordinate for column sorting.
    public func centerX() -> Float {
        return points.map { $0.0 }.reduce(0, +) / Float(points.count)
    }

    /// Approximate height.
    public func height() -> Float {
        let ys = points.map { $0.1 }
        return (ys.max() ?? 0) - (ys.min() ?? 0)
    }
}

/// Final OCR result.
public struct OCRResult {
    public let text: String
    public let boundingBox: TextBox
    public let confidence: Float
    public var rowIndex: Int = -1
    public var columnIndex: Int = -1

    public init(text: String, boundingBox: TextBox, confidence: Float) {
        self.text = text
        self.boundingBox = boundingBox
        self.confidence = confidence
    }
}
