import Foundation
import UIKit
import Vision
import VisionKit

/// Document Scanner for iOS using Vision framework.
///
/// This class provides document detection and cropping functionality
/// specifically optimized for ID cards and documents like Kartu Keluarga.
///
/// Usage:
/// ```swift
/// let scanner = DocumentScanner()
/// let croppedImage = try await scanner.detectAndCropDocument(from: image)
/// let ocrResults = try await ocrService.processImage(croppedImage)
/// ```
@available(iOS 14.0, *)
public final class DocumentScanner {

    public init() {}

    // MARK: - Document Detection

    /// Detect and crop a document from an image.
    ///
    /// - Parameter image: Input UIImage containing the document
    /// - Returns: Cropped and perspective-corrected document image
    public func detectAndCropDocument(from image: UIImage) async throws -> UIImage {
        guard let cgImage = image.cgImage else {
            throw DocumentScannerError.invalidImage
        }

        // Use Vision to detect rectangles
        let request = VNDetectRectanglesRequest()
        request.minimumAspectRatio = 0.3
        request.maximumAspectRatio = 1.0
        request.minimumSize = 0.2
        request.minimumConfidence = 0.5
        request.maximumObservations = 1

        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])

        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    try handler.perform([request])

                    guard let observation = request.results?.first else {
                        // No rectangle detected, return original image
                        continuation.resume(returning: image)
                        return
                    }

                    // Apply perspective correction
                    if let correctedImage = self.perspectiveCorrect(
                        cgImage: cgImage,
                        observation: observation
                    ) {
                        continuation.resume(returning: correctedImage)
                    } else {
                        continuation.resume(returning: image)
                    }
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Detect document rectangle without cropping.
    ///
    /// - Parameter image: Input UIImage
    /// - Returns: Detected rectangle corners in normalized coordinates (0-1)
    public func detectDocumentRectangle(in image: UIImage) async throws -> [CGPoint]? {
        guard let cgImage = image.cgImage else {
            throw DocumentScannerError.invalidImage
        }

        let request = VNDetectRectanglesRequest()
        request.minimumAspectRatio = 0.3
        request.maximumAspectRatio = 1.0
        request.minimumSize = 0.2
        request.minimumConfidence = 0.5
        request.maximumObservations = 1

        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])

        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    try handler.perform([request])

                    guard let observation = request.results?.first else {
                        continuation.resume(returning: nil)
                        return
                    }

                    let corners = [
                        observation.topLeft,
                        observation.topRight,
                        observation.bottomRight,
                        observation.bottomLeft
                    ]

                    continuation.resume(returning: corners)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    // MARK: - Perspective Correction

    /// Apply perspective correction to crop and straighten the document.
    private func perspectiveCorrect(
        cgImage: CGImage,
        observation: VNRectangleObservation
    ) -> UIImage? {

        let imageWidth = CGFloat(cgImage.width)
        let imageHeight = CGFloat(cgImage.height)

        // Convert normalized coordinates to image coordinates
        // Note: Vision uses bottom-left origin, Core Image uses top-left
        let topLeft = CGPoint(
            x: observation.topLeft.x * imageWidth,
            y: (1 - observation.topLeft.y) * imageHeight
        )
        let topRight = CGPoint(
            x: observation.topRight.x * imageWidth,
            y: (1 - observation.topRight.y) * imageHeight
        )
        let bottomLeft = CGPoint(
            x: observation.bottomLeft.x * imageWidth,
            y: (1 - observation.bottomLeft.y) * imageHeight
        )
        let bottomRight = CGPoint(
            x: observation.bottomRight.x * imageWidth,
            y: (1 - observation.bottomRight.y) * imageHeight
        )

        // Calculate output dimensions
        let widthTop = hypot(topRight.x - topLeft.x, topRight.y - topLeft.y)
        let widthBottom = hypot(bottomRight.x - bottomLeft.x, bottomRight.y - bottomLeft.y)
        let outputWidth = max(widthTop, widthBottom)

        let heightLeft = hypot(bottomLeft.x - topLeft.x, bottomLeft.y - topLeft.y)
        let heightRight = hypot(bottomRight.x - topRight.x, bottomRight.y - topRight.y)
        let outputHeight = max(heightLeft, heightRight)

        guard outputWidth > 0, outputHeight > 0 else { return nil }

        // Create CIImage from CGImage
        let ciImage = CIImage(cgImage: cgImage)

        // Apply perspective correction filter
        guard let perspectiveFilter = CIFilter(name: "CIPerspectiveCorrection") else {
            return nil
        }

        perspectiveFilter.setValue(ciImage, forKey: kCIInputImageKey)
        perspectiveFilter.setValue(CIVector(cgPoint: topLeft), forKey: "inputTopLeft")
        perspectiveFilter.setValue(CIVector(cgPoint: topRight), forKey: "inputTopRight")
        perspectiveFilter.setValue(CIVector(cgPoint: bottomLeft), forKey: "inputBottomLeft")
        perspectiveFilter.setValue(CIVector(cgPoint: bottomRight), forKey: "inputBottomRight")

        guard let outputImage = perspectiveFilter.outputImage else {
            return nil
        }

        // Render to CGImage
        let context = CIContext()
        guard let correctedCGImage = context.createCGImage(outputImage, from: outputImage.extent) else {
            return nil
        }

        return UIImage(cgImage: correctedCGImage)
    }

    // MARK: - Image Enhancement

    /// Enhance document image for better OCR accuracy.
    ///
    /// - Parameter image: Input document image
    /// - Returns: Enhanced image with improved contrast
    public func enhanceForOCR(_ image: UIImage) -> UIImage {
        guard let cgImage = image.cgImage else { return image }

        let ciImage = CIImage(cgImage: cgImage)

        // Apply document enhancement filters
        var enhancedImage = ciImage

        // 1. Auto-adjust exposure
        if let autoAdjustFilter = CIFilter(name: "CIColorControls") {
            autoAdjustFilter.setValue(enhancedImage, forKey: kCIInputImageKey)
            autoAdjustFilter.setValue(1.1, forKey: kCIInputContrastKey) // Slight contrast boost
            autoAdjustFilter.setValue(0.0, forKey: kCIInputBrightnessKey)
            autoAdjustFilter.setValue(1.0, forKey: kCIInputSaturationKey)

            if let output = autoAdjustFilter.outputImage {
                enhancedImage = output
            }
        }

        // 2. Sharpen
        if let sharpenFilter = CIFilter(name: "CISharpenLuminance") {
            sharpenFilter.setValue(enhancedImage, forKey: kCIInputImageKey)
            sharpenFilter.setValue(0.4, forKey: kCIInputSharpnessKey)

            if let output = sharpenFilter.outputImage {
                enhancedImage = output
            }
        }

        // 3. Reduce noise
        if let noiseReductionFilter = CIFilter(name: "CINoiseReduction") {
            noiseReductionFilter.setValue(enhancedImage, forKey: kCIInputImageKey)
            noiseReductionFilter.setValue(0.02, forKey: "inputNoiseLevel")
            noiseReductionFilter.setValue(0.4, forKey: "inputSharpness")

            if let output = noiseReductionFilter.outputImage {
                enhancedImage = output
            }
        }

        // Render final image
        let context = CIContext()
        guard let outputCGImage = context.createCGImage(enhancedImage, from: enhancedImage.extent) else {
            return image
        }

        return UIImage(cgImage: outputCGImage)
    }

    /// Convert image to grayscale for text detection.
    ///
    /// - Parameter image: Input image
    /// - Returns: Grayscale image
    public func convertToGrayscale(_ image: UIImage) -> UIImage {
        guard let cgImage = image.cgImage else { return image }

        let ciImage = CIImage(cgImage: cgImage)

        guard let grayscaleFilter = CIFilter(name: "CIPhotoEffectMono") else {
            return image
        }

        grayscaleFilter.setValue(ciImage, forKey: kCIInputImageKey)

        guard let outputImage = grayscaleFilter.outputImage else {
            return image
        }

        let context = CIContext()
        guard let outputCGImage = context.createCGImage(outputImage, from: outputImage.extent) else {
            return image
        }

        return UIImage(cgImage: outputCGImage)
    }
}

// MARK: - VisionKit Document Scanner (iOS 13+)

@available(iOS 13.0, *)
public extension DocumentScanner {

    /// Present the system document scanner.
    ///
    /// - Parameter viewController: View controller to present from
    /// - Returns: Array of scanned document images
    @MainActor
    func presentDocumentScanner(
        from viewController: UIViewController
    ) async throws -> [UIImage] {
        guard VNDocumentCameraViewController.isSupported else {
            throw DocumentScannerError.notSupported
        }

        return try await withCheckedThrowingContinuation { continuation in
            let scannerVC = VNDocumentCameraViewController()
            let delegate = DocumentScannerDelegate(continuation: continuation)

            // Store delegate to prevent deallocation
            objc_setAssociatedObject(
                scannerVC,
                &AssociatedKeys.delegateKey,
                delegate,
                .OBJC_ASSOCIATION_RETAIN
            )

            scannerVC.delegate = delegate
            viewController.present(scannerVC, animated: true)
        }
    }
}

// MARK: - Document Scanner Delegate

@available(iOS 13.0, *)
private final class DocumentScannerDelegate: NSObject, VNDocumentCameraViewControllerDelegate {

    private let continuation: CheckedContinuation<[UIImage], Error>
    private var hasResumed = false

    init(continuation: CheckedContinuation<[UIImage], Error>) {
        self.continuation = continuation
    }

    func documentCameraViewController(
        _ controller: VNDocumentCameraViewController,
        didFinishWith scan: VNDocumentCameraScan
    ) {
        guard !hasResumed else { return }
        hasResumed = true

        var images: [UIImage] = []
        for i in 0..<scan.pageCount {
            images.append(scan.imageOfPage(at: i))
        }

        controller.dismiss(animated: true) {
            self.continuation.resume(returning: images)
        }
    }

    func documentCameraViewController(
        _ controller: VNDocumentCameraViewController,
        didFailWithError error: Error
    ) {
        guard !hasResumed else { return }
        hasResumed = true

        controller.dismiss(animated: true) {
            self.continuation.resume(throwing: error)
        }
    }

    func documentCameraViewControllerDidCancel(_ controller: VNDocumentCameraViewController) {
        guard !hasResumed else { return }
        hasResumed = true

        controller.dismiss(animated: true) {
            self.continuation.resume(throwing: DocumentScannerError.cancelled)
        }
    }
}

private enum AssociatedKeys {
    static var delegateKey = 0
}

// MARK: - Error Types

public enum DocumentScannerError: Error, LocalizedError {
    case invalidImage
    case noDocumentDetected
    case notSupported
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .invalidImage:
            return "Invalid input image"
        case .noDocumentDetected:
            return "No document detected in the image"
        case .notSupported:
            return "Document scanning is not supported on this device"
        case .cancelled:
            return "Document scanning was cancelled"
        }
    }
}
