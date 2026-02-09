package com.example.ocrapp

import kotlin.math.abs

/**
 * Table Sorter for structured documents like Kartu Keluarga.
 *
 * This class groups OCR results into rows and columns based on
 * their spatial positions, enabling structured data extraction
 * from table-like documents.
 *
 * Algorithm:
 * 1. Group texts by Y-coordinate (same row = similar Y)
 * 2. Sort each row by X-coordinate (left to right)
 * 3. Assign row and column indices
 */
class TableSorter {

    companion object {
        // Tolerance factor for row grouping (relative to text height)
        private const val ROW_TOLERANCE_FACTOR = 0.5f

        // Minimum gap between columns (relative to average char width)
        private const val COLUMN_GAP_FACTOR = 0.3f
    }

    /**
     * Sort OCR results into table structure.
     *
     * @param results List of OCR results with bounding boxes
     * @return Sorted list with row and column indices assigned
     */
    fun sortIntoTable(results: List<OCRResult>): List<OCRResult> {
        if (results.isEmpty()) return emptyList()

        // Calculate adaptive row tolerance based on average text height
        val avgHeight = results.map { it.boundingBox.height() }.average().toFloat()
        val rowTolerance = avgHeight * ROW_TOLERANCE_FACTOR

        // Group results into rows
        val rows = groupIntoRows(results, rowTolerance)

        // Sort each row by X coordinate and assign indices
        val sortedResults = mutableListOf<OCRResult>()

        rows.forEachIndexed { rowIndex, rowItems ->
            // Sort row items by X coordinate
            val sortedRow = rowItems.sortedBy { it.boundingBox.centerX() }

            // Assign column indices
            sortedRow.forEachIndexed { colIndex, result ->
                result.rowIndex = rowIndex
                result.columnIndex = colIndex
                sortedResults.add(result)
            }
        }

        return sortedResults
    }

    /**
     * Group results into rows based on Y-coordinate similarity.
     */
    private fun groupIntoRows(
        results: List<OCRResult>,
        tolerance: Float
    ): List<List<OCRResult>> {
        if (results.isEmpty()) return emptyList()

        // Sort by Y coordinate first
        val sortedByY = results.sortedBy { it.boundingBox.centerY() }

        val rows = mutableListOf<MutableList<OCRResult>>()
        var currentRow = mutableListOf<OCRResult>()
        var currentRowY = sortedByY[0].boundingBox.centerY()

        for (result in sortedByY) {
            val resultY = result.boundingBox.centerY()

            if (abs(resultY - currentRowY) <= tolerance) {
                // Same row
                currentRow.add(result)
            } else {
                // New row
                if (currentRow.isNotEmpty()) {
                    rows.add(currentRow)
                }
                currentRow = mutableListOf(result)
                currentRowY = resultY
            }
        }

        // Add last row
        if (currentRow.isNotEmpty()) {
            rows.add(currentRow)
        }

        return rows
    }

    /**
     * Extract structured table data as a 2D list.
     *
     * @param results Sorted OCR results
     * @return 2D list where each inner list is a row of text values
     */
    fun extractTableData(results: List<OCRResult>): List<List<String>> {
        if (results.isEmpty()) return emptyList()

        val maxRow = results.maxOf { it.rowIndex }
        val table = MutableList(maxRow + 1) { mutableListOf<String>() }

        // Group by row
        val byRow = results.groupBy { it.rowIndex }

        for (rowIndex in 0..maxRow) {
            val rowItems = byRow[rowIndex]?.sortedBy { it.columnIndex } ?: emptyList()
            table[rowIndex] = rowItems.map { it.text }.toMutableList()
        }

        return table
    }

    /**
     * Extract key-value pairs for Kartu Keluarga fields.
     *
     * This method identifies label-value pairs commonly found in KK documents:
     * - No. KK: xxxxx
     * - Nama Kepala Keluarga: xxxxx
     * - Alamat: xxxxx
     * etc.
     */
    fun extractKeyValuePairs(results: List<OCRResult>): Map<String, String> {
        val pairs = mutableMapOf<String, String>()
        val sortedResults = sortIntoTable(results)

        // Common KK field labels (Indonesian)
        val fieldLabels = listOf(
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
        )

        // Group by rows
        val byRow = sortedResults.groupBy { it.rowIndex }

        for ((_, rowItems) in byRow) {
            val rowText = rowItems.sortedBy { it.columnIndex }

            if (rowText.size >= 2) {
                // Check if first item looks like a label
                val possibleLabel = rowText[0].text.trim()
                val possibleValue = rowText.drop(1).joinToString(" ") { it.text.trim() }

                // Match against known field labels
                val matchedLabel = fieldLabels.find { label ->
                    possibleLabel.contains(label, ignoreCase = true) ||
                            label.contains(possibleLabel, ignoreCase = true)
                }

                if (matchedLabel != null) {
                    pairs[matchedLabel] = possibleValue
                } else if (possibleLabel.endsWith(":")) {
                    // Generic label detection
                    pairs[possibleLabel.removeSuffix(":")] = possibleValue
                }
            }
        }

        return pairs
    }

    /**
     * Extract family member data from the table section of Kartu Keluarga.
     *
     * The KK typically has a table with columns:
     * No | NIK | Nama | Jenis Kelamin | Tempat Lahir | Tgl Lahir | Agama | Pendidikan | Pekerjaan | Status | Hubungan
     */
    fun extractFamilyMembers(results: List<OCRResult>): List<FamilyMember> {
        val sortedResults = sortIntoTable(results)
        val members = mutableListOf<FamilyMember>()

        // Find the table header row
        val headerKeywords = listOf("NIK", "Nama", "Jenis Kelamin", "Lahir")
        val byRow = sortedResults.groupBy { it.rowIndex }

        var headerRowIndex = -1
        for ((rowIndex, rowItems) in byRow) {
            val rowText = rowItems.joinToString(" ") { it.text }
            if (headerKeywords.any { rowText.contains(it, ignoreCase = true) }) {
                headerRowIndex = rowIndex
                break
            }
        }

        if (headerRowIndex == -1) return members

        // Process rows after header
        for ((rowIndex, rowItems) in byRow) {
            if (rowIndex <= headerRowIndex) continue

            val columns = rowItems.sortedBy { it.columnIndex }.map { it.text.trim() }

            if (columns.isEmpty()) continue

            // Skip if first column doesn't look like a number (row number)
            val firstCol = columns.getOrNull(0) ?: ""
            if (!firstCol.any { it.isDigit() }) continue

            // Parse family member data
            // Typical column order: No, NIK, Nama, JK, Tempat Lahir, Tgl Lahir, Agama, Pendidikan, Pekerjaan, Status, Hubungan
            val member = FamilyMember(
                nik = extractNIK(columns),
                nama = columns.getOrNull(2) ?: "",
                jenisKelamin = columns.getOrNull(3) ?: "",
                tempatLahir = columns.getOrNull(4) ?: "",
                tanggalLahir = columns.getOrNull(5) ?: "",
                agama = columns.getOrNull(6) ?: "",
                pendidikan = columns.getOrNull(7) ?: "",
                pekerjaan = columns.getOrNull(8) ?: "",
                statusPerkawinan = columns.getOrNull(9) ?: "",
                hubunganKeluarga = columns.getOrNull(10) ?: ""
            )

            if (member.nik.isNotBlank() || member.nama.isNotBlank()) {
                members.add(member)
            }
        }

        return members
    }

    /**
     * Extract NIK (16-digit Indonesian ID number) from columns.
     */
    private fun extractNIK(columns: List<String>): String {
        // NIK is typically in column 1 (after row number)
        val nikColumn = columns.getOrNull(1) ?: ""

        // Clean and validate NIK format
        val cleaned = nikColumn.replace(Regex("[^0-9]"), "")

        return if (cleaned.length == 16) cleaned else nikColumn
    }
}

/**
 * Data class representing a family member from Kartu Keluarga.
 */
data class FamilyMember(
    val nik: String,
    val nama: String,
    val jenisKelamin: String,
    val tempatLahir: String,
    val tanggalLahir: String,
    val agama: String,
    val pendidikan: String,
    val pekerjaan: String,
    val statusPerkawinan: String,
    val hubunganKeluarga: String
)

/**
 * Data class for structured Kartu Keluarga data.
 */
data class KartuKeluargaData(
    val noKK: String,
    val namaKepalaKeluarga: String,
    val alamat: String,
    val rtRw: String,
    val kelurahan: String,
    val kecamatan: String,
    val kabupatenKota: String,
    val provinsi: String,
    val kodePos: String,
    val familyMembers: List<FamilyMember>
)
