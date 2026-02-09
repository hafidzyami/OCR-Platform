import Foundation

/// Table Sorter for structured documents like Kartu Keluarga.
///
/// This class groups OCR results into rows and columns based on
/// their spatial positions, enabling structured data extraction
/// from table-like documents.
///
/// Algorithm:
/// 1. Group texts by Y-coordinate (same row = similar Y)
/// 2. Sort each row by X-coordinate (left to right)
/// 3. Assign row and column indices
public final class TableSorter {

    /// Tolerance factor for row grouping (relative to text height)
    private let rowToleranceFactor: Float = 0.5

    public init() {}

    /// Sort OCR results into table structure.
    ///
    /// - Parameter results: List of OCR results with bounding boxes
    /// - Returns: Sorted array with row and column indices assigned
    public func sortIntoTable(_ results: [OCRResult]) -> [OCRResult] {
        guard !results.isEmpty else { return [] }

        // Calculate adaptive row tolerance based on average text height
        let avgHeight = results.map { $0.boundingBox.height() }.reduce(0, +) / Float(results.count)
        let rowTolerance = avgHeight * rowToleranceFactor

        // Group results into rows
        let rows = groupIntoRows(results, tolerance: rowTolerance)

        // Sort each row by X coordinate and assign indices
        var sortedResults: [OCRResult] = []

        for (rowIndex, rowItems) in rows.enumerated() {
            // Sort row items by X coordinate
            let sortedRow = rowItems.sorted { $0.boundingBox.centerX() < $1.boundingBox.centerX() }

            // Assign column indices
            for (colIndex, var result) in sortedRow.enumerated() {
                result.rowIndex = rowIndex
                result.columnIndex = colIndex
                sortedResults.append(result)
            }
        }

        return sortedResults
    }

    /// Group results into rows based on Y-coordinate similarity.
    private func groupIntoRows(_ results: [OCRResult], tolerance: Float) -> [[OCRResult]] {
        guard !results.isEmpty else { return [] }

        // Sort by Y coordinate first
        let sortedByY = results.sorted { $0.boundingBox.centerY() < $1.boundingBox.centerY() }

        var rows: [[OCRResult]] = []
        var currentRow: [OCRResult] = []
        var currentRowY = sortedByY[0].boundingBox.centerY()

        for result in sortedByY {
            let resultY = result.boundingBox.centerY()

            if abs(resultY - currentRowY) <= tolerance {
                // Same row
                currentRow.append(result)
            } else {
                // New row
                if !currentRow.isEmpty {
                    rows.append(currentRow)
                }
                currentRow = [result]
                currentRowY = resultY
            }
        }

        // Add last row
        if !currentRow.isEmpty {
            rows.append(currentRow)
        }

        return rows
    }

    /// Extract structured table data as a 2D array.
    ///
    /// - Parameter results: Sorted OCR results
    /// - Returns: 2D array where each inner array is a row of text values
    public func extractTableData(_ results: [OCRResult]) -> [[String]] {
        guard !results.isEmpty else { return [] }

        let maxRow = results.map { $0.rowIndex }.max() ?? 0
        var table: [[String]] = Array(repeating: [], count: maxRow + 1)

        // Group by row
        let byRow = Dictionary(grouping: results) { $0.rowIndex }

        for rowIndex in 0...maxRow {
            let rowItems = (byRow[rowIndex] ?? []).sorted { $0.columnIndex < $1.columnIndex }
            table[rowIndex] = rowItems.map { $0.text }
        }

        return table
    }

    /// Extract key-value pairs for Kartu Keluarga fields.
    ///
    /// This method identifies label-value pairs commonly found in KK documents.
    public func extractKeyValuePairs(_ results: [OCRResult]) -> [String: String] {
        var pairs: [String: String] = [:]
        let sortedResults = sortIntoTable(results)

        // Common KK field labels (Indonesian)
        let fieldLabels = [
            "No. KK", "No.KK", "Nomor KK",
            "Nama Kepala Keluarga", "Kepala Keluarga",
            "Alamat", "RT/RW", "RT / RW",
            "Desa/Kelurahan", "Kecamatan",
            "Kabupaten/Kota", "Kode Pos",
            "Provinsi",
            "NIK", "Nama Lengkap", "Nama",
            "Jenis Kelamin", "JK",
            "Tempat Lahir", "Tanggal Lahir", "Tgl Lahir",
            "Agama", "Pendidikan",
            "Jenis Pekerjaan", "Pekerjaan",
            "Status Perkawinan", "Status",
            "Status Hubungan", "Hubungan Keluarga",
            "Kewarganegaraan", "WNI"
        ]

        // Group by rows
        let byRow = Dictionary(grouping: sortedResults) { $0.rowIndex }

        for (_, rowItems) in byRow {
            let rowText = rowItems.sorted { $0.columnIndex < $1.columnIndex }

            guard rowText.count >= 2 else { continue }

            // Check if first item looks like a label
            let possibleLabel = rowText[0].text.trimmingCharacters(in: .whitespaces)
            let possibleValue = rowText.dropFirst()
                .map { $0.text.trimmingCharacters(in: .whitespaces) }
                .joined(separator: " ")

            // Match against known field labels
            let matchedLabel = fieldLabels.first { label in
                possibleLabel.localizedCaseInsensitiveContains(label) ||
                label.localizedCaseInsensitiveContains(possibleLabel)
            }

            if let matchedLabel = matchedLabel {
                pairs[matchedLabel] = possibleValue
            } else if possibleLabel.hasSuffix(":") {
                // Generic label detection
                let key = String(possibleLabel.dropLast())
                pairs[key] = possibleValue
            }
        }

        return pairs
    }

    /// Extract family member data from the table section of Kartu Keluarga.
    ///
    /// The KK typically has a table with columns:
    /// No | NIK | Nama | Jenis Kelamin | Tempat Lahir | Tgl Lahir | Agama | Pendidikan | Pekerjaan | Status | Hubungan
    public func extractFamilyMembers(_ results: [OCRResult]) -> [FamilyMember] {
        let sortedResults = sortIntoTable(results)
        var members: [FamilyMember] = []

        // Find the table header row
        let headerKeywords = ["NIK", "Nama", "Jenis Kelamin", "Lahir"]
        let byRow = Dictionary(grouping: sortedResults) { $0.rowIndex }

        var headerRowIndex = -1
        for (rowIndex, rowItems) in byRow {
            let rowText = rowItems.map { $0.text }.joined(separator: " ")
            if headerKeywords.contains(where: { rowText.localizedCaseInsensitiveContains($0) }) {
                headerRowIndex = rowIndex
                break
            }
        }

        guard headerRowIndex >= 0 else { return members }

        // Process rows after header
        for (rowIndex, rowItems) in byRow {
            guard rowIndex > headerRowIndex else { continue }

            let columns = rowItems
                .sorted { $0.columnIndex < $1.columnIndex }
                .map { $0.text.trimmingCharacters(in: .whitespaces) }

            guard !columns.isEmpty else { continue }

            // Skip if first column doesn't look like a number
            let firstCol = columns.first ?? ""
            guard firstCol.contains(where: { $0.isNumber }) else { continue }

            // Parse family member data
            let member = FamilyMember(
                nik: extractNIK(from: columns),
                nama: columns.count > 2 ? columns[2] : "",
                jenisKelamin: columns.count > 3 ? columns[3] : "",
                tempatLahir: columns.count > 4 ? columns[4] : "",
                tanggalLahir: columns.count > 5 ? columns[5] : "",
                agama: columns.count > 6 ? columns[6] : "",
                pendidikan: columns.count > 7 ? columns[7] : "",
                pekerjaan: columns.count > 8 ? columns[8] : "",
                statusPerkawinan: columns.count > 9 ? columns[9] : "",
                hubunganKeluarga: columns.count > 10 ? columns[10] : ""
            )

            if !member.nik.isEmpty || !member.nama.isEmpty {
                members.append(member)
            }
        }

        return members
    }

    /// Extract NIK (16-digit Indonesian ID number) from columns.
    private func extractNIK(from columns: [String]) -> String {
        guard columns.count > 1 else { return "" }

        let nikColumn = columns[1]
        let cleaned = nikColumn.filter { $0.isNumber }

        return cleaned.count == 16 ? cleaned : nikColumn
    }
}

// MARK: - Data Models

/// Family member data from Kartu Keluarga.
public struct FamilyMember {
    public let nik: String
    public let nama: String
    public let jenisKelamin: String
    public let tempatLahir: String
    public let tanggalLahir: String
    public let agama: String
    public let pendidikan: String
    public let pekerjaan: String
    public let statusPerkawinan: String
    public let hubunganKeluarga: String

    public init(
        nik: String,
        nama: String,
        jenisKelamin: String,
        tempatLahir: String,
        tanggalLahir: String,
        agama: String,
        pendidikan: String,
        pekerjaan: String,
        statusPerkawinan: String,
        hubunganKeluarga: String
    ) {
        self.nik = nik
        self.nama = nama
        self.jenisKelamin = jenisKelamin
        self.tempatLahir = tempatLahir
        self.tanggalLahir = tanggalLahir
        self.agama = agama
        self.pendidikan = pendidikan
        self.pekerjaan = pekerjaan
        self.statusPerkawinan = statusPerkawinan
        self.hubunganKeluarga = hubunganKeluarga
    }
}

/// Structured Kartu Keluarga data.
public struct KartuKeluargaData {
    public let noKK: String
    public let namaKepalaKeluarga: String
    public let alamat: String
    public let rtRw: String
    public let kelurahan: String
    public let kecamatan: String
    public let kabupatenKota: String
    public let provinsi: String
    public let kodePos: String
    public let familyMembers: [FamilyMember]

    public init(
        noKK: String,
        namaKepalaKeluarga: String,
        alamat: String,
        rtRw: String,
        kelurahan: String,
        kecamatan: String,
        kabupatenKota: String,
        provinsi: String,
        kodePos: String,
        familyMembers: [FamilyMember]
    ) {
        self.noKK = noKK
        self.namaKepalaKeluarga = namaKepalaKeluarga
        self.alamat = alamat
        self.rtRw = rtRw
        self.kelurahan = kelurahan
        self.kecamatan = kecamatan
        self.kabupatenKota = kabupatenKota
        self.provinsi = provinsi
        self.kodePos = kodePos
        self.familyMembers = familyMembers
    }
}
