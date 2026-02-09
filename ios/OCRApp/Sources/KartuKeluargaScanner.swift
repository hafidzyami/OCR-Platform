import UIKit
import Vision

/// Complete Kartu Keluarga Scanner example for iOS.
///
/// This demonstrates the full flow:
/// 1. Initialize OCR service (once)
/// 2. Scan/capture document with Vision framework
/// 3. Process with PP-OCRv5 ONNX models
/// 4. Extract structured data
///
/// Usage:
/// ```swift
/// let scanner = try KartuKeluargaScanner()
/// let data = try await scanner.scan(image: capturedImage)
/// print(data.noKK)
/// ```
@available(iOS 14.0, *)
public final class KartuKeluargaScanner {

    private let ocrService: OCRService
    private let documentScanner: DocumentScanner
    private let tableSorter: TableSorter

    /// Initialize the scanner with ONNX models.
    ///
    /// - Throws: `OCRError` if models cannot be loaded
    public init() throws {
        self.ocrService = try OCRService()
        self.documentScanner = DocumentScanner()
        self.tableSorter = TableSorter()
    }

    // MARK: - Main Scanning Methods

    /// Scan a Kartu Keluarga image and extract structured data.
    ///
    /// - Parameter image: Input UIImage (can be raw camera capture)
    /// - Parameter autoCorrect: Whether to apply document detection and perspective correction
    /// - Returns: Structured `KartuKeluargaData` object
    public func scan(
        image: UIImage,
        autoCorrect: Bool = true
    ) async throws -> KartuKeluargaData {

        // Step 1: Document detection and correction (optional)
        let processedImage: UIImage
        if autoCorrect {
            processedImage = try await documentScanner.detectAndCropDocument(from: image)
        } else {
            processedImage = image
        }

        // Step 2: Enhance image for OCR
        let enhancedImage = documentScanner.enhanceForOCR(processedImage)

        // Step 3: Run OCR
        let results = try await ocrService.processImage(enhancedImage)

        guard !results.isEmpty else {
            throw KartuKeluargaScannerError.noTextDetected
        }

        // Step 4: Extract structured data
        return extractKartuKeluargaData(from: results)
    }

    /// Scan using the system document camera.
    ///
    /// - Parameter viewController: View controller to present the scanner from
    /// - Returns: Structured `KartuKeluargaData` for the first scanned page
    @MainActor
    public func scanWithCamera(
        from viewController: UIViewController
    ) async throws -> KartuKeluargaData {

        let scannedImages = try await documentScanner.presentDocumentScanner(from: viewController)

        guard let firstImage = scannedImages.first else {
            throw KartuKeluargaScannerError.noImageCaptured
        }

        return try await scan(image: firstImage, autoCorrect: false)
    }

    // MARK: - Data Extraction

    /// Extract structured Kartu Keluarga data from OCR results.
    private func extractKartuKeluargaData(from results: [OCRResult]) -> KartuKeluargaData {

        // Get key-value pairs
        let keyValuePairs = tableSorter.extractKeyValuePairs(results)

        // Get family members
        let familyMembers = tableSorter.extractFamilyMembers(results)

        // Build structured data
        return KartuKeluargaData(
            noKK: keyValuePairs["No. KK"] ?? keyValuePairs["Nomor KK"] ?? "",
            namaKepalaKeluarga: keyValuePairs["Nama Kepala Keluarga"] ?? keyValuePairs["Kepala Keluarga"] ?? "",
            alamat: keyValuePairs["Alamat"] ?? "",
            rtRw: keyValuePairs["RT/RW"] ?? keyValuePairs["RT / RW"] ?? "",
            kelurahan: keyValuePairs["Desa/Kelurahan"] ?? "",
            kecamatan: keyValuePairs["Kecamatan"] ?? "",
            kabupatenKota: keyValuePairs["Kabupaten/Kota"] ?? "",
            provinsi: keyValuePairs["Provinsi"] ?? "",
            kodePos: keyValuePairs["Kode Pos"] ?? "",
            familyMembers: familyMembers
        )
    }

    // MARK: - Batch Processing

    /// Process multiple images (e.g., front and back of document).
    ///
    /// - Parameter images: Array of images to process
    /// - Returns: Combined OCR results from all images
    public func batchProcess(images: [UIImage]) async throws -> [OCRResult] {
        var allResults: [OCRResult] = []

        for (index, image) in images.enumerated() {
            let results = try await ocrService.processImage(image)

            // Offset row indices for subsequent pages
            let offsetResults = results.map { result -> OCRResult in
                var modified = result
                modified.rowIndex += allResults.count > 0 ? (allResults.map { $0.rowIndex }.max() ?? 0) + 1 : 0
                return modified
            }

            allResults.append(contentsOf: offsetResults)
        }

        return allResults
    }

    // MARK: - Validation

    /// Validate extracted Kartu Keluarga data.
    ///
    /// - Parameter data: Extracted data to validate
    /// - Returns: Validation result with any errors found
    public func validate(_ data: KartuKeluargaData) -> ValidationResult {
        var errors: [String] = []

        // Validate No. KK (should be 16 digits)
        let cleanedKK = data.noKK.filter { $0.isNumber }
        if cleanedKK.count != 16 {
            errors.append("No. KK should be 16 digits (found \(cleanedKK.count))")
        }

        // Validate each family member's NIK
        for (index, member) in data.familyMembers.enumerated() {
            let cleanedNIK = member.nik.filter { $0.isNumber }
            if cleanedNIK.count != 16 && !member.nik.isEmpty {
                errors.append("Family member \(index + 1) NIK should be 16 digits")
            }
        }

        // Check required fields
        if data.namaKepalaKeluarga.isEmpty {
            errors.append("Missing Nama Kepala Keluarga")
        }

        if data.alamat.isEmpty {
            errors.append("Missing Alamat")
        }

        return ValidationResult(
            isValid: errors.isEmpty,
            errors: errors,
            warnings: []
        )
    }
}

// MARK: - Supporting Types

/// Error types for Kartu Keluarga scanning.
public enum KartuKeluargaScannerError: Error, LocalizedError {
    case noTextDetected
    case noImageCaptured
    case invalidDocument
    case processingFailed(String)

    public var errorDescription: String? {
        switch self {
        case .noTextDetected:
            return "No text was detected in the image. Please ensure the document is clearly visible."
        case .noImageCaptured:
            return "No image was captured from the scanner."
        case .invalidDocument:
            return "The document does not appear to be a valid Kartu Keluarga."
        case .processingFailed(let reason):
            return "Processing failed: \(reason)"
        }
    }
}

/// Result of data validation.
public struct ValidationResult {
    public let isValid: Bool
    public let errors: [String]
    public let warnings: [String]
}

// MARK: - SwiftUI Integration Example

#if canImport(SwiftUI)
import SwiftUI

/// SwiftUI view for Kartu Keluarga scanning.
@available(iOS 14.0, *)
public struct KartuKeluargaScannerView: View {
    @State private var scannedData: KartuKeluargaData?
    @State private var isScanning = false
    @State private var errorMessage: String?

    private let scanner: KartuKeluargaScanner?

    public init() {
        self.scanner = try? KartuKeluargaScanner()
    }

    public var body: some View {
        VStack(spacing: 20) {
            if let data = scannedData {
                // Display results
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("No. KK: \(data.noKK)")
                            .font(.headline)

                        Text("Kepala Keluarga: \(data.namaKepalaKeluarga)")

                        Text("Alamat: \(data.alamat)")
                            .font(.caption)

                        Divider()

                        Text("Anggota Keluarga (\(data.familyMembers.count))")
                            .font(.headline)

                        ForEach(Array(data.familyMembers.enumerated()), id: \.offset) { index, member in
                            VStack(alignment: .leading) {
                                Text("\(index + 1). \(member.nama)")
                                    .fontWeight(.medium)
                                Text("NIK: \(member.nik)")
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                            .padding(.vertical, 4)
                        }
                    }
                    .padding()
                }
            } else {
                // Scan button
                Button(action: startScanning) {
                    Label("Scan Kartu Keluarga", systemImage: "doc.viewfinder")
                        .font(.title2)
                        .padding()
                        .background(Color.blue)
                        .foregroundColor(.white)
                        .cornerRadius(12)
                }
                .disabled(isScanning)
            }

            if let error = errorMessage {
                Text(error)
                    .foregroundColor(.red)
                    .font(.caption)
            }
        }
        .padding()
    }

    private func startScanning() {
        // Implementation would use UIViewControllerRepresentable
        // to present the document scanner
        isScanning = true

        Task {
            do {
                // For demo, use a test image
                // In real app, use scanner.scanWithCamera(from:)
                if let testImage = UIImage(named: "test_kk") {
                    scannedData = try await scanner?.scan(image: testImage)
                }
            } catch {
                errorMessage = error.localizedDescription
            }
            isScanning = false
        }
    }
}
#endif
