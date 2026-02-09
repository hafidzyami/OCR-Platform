package com.example.ocrapp

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.InputStream

/**
 * Example Activity demonstrating PP-OCRv5 Mobile usage for Kartu Keluarga scanning.
 *
 * This shows the complete flow:
 * 1. Initialize OCR model executor (once)
 * 2. Process image with detection + recognition
 * 3. Sort results into table structure
 * 4. Extract structured Kartu Keluarga data
 */
class MainActivity : ComponentActivity() {

    companion object {
        private const val TAG = "OCRApp"
    }

    // Reuse executor across multiple scans
    private lateinit var ocrExecutor: OCRModelExecutor

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Initialize OCR executor on app start
        initializeOCR()
    }

    private fun initializeOCR() {
        lifecycleScope.launch {
            try {
                ocrExecutor = OCRModelExecutor(applicationContext)
                ocrExecutor.initialize()

                Log.i(TAG, "OCR models loaded successfully")
                showToast("OCR Ready")

            } catch (e: Exception) {
                Log.e(TAG, "Failed to initialize OCR", e)
                showToast("Failed to load OCR models: ${e.message}")
            }
        }
    }

    /**
     * Process a Kartu Keluarga image and extract data.
     *
     * Call this from your camera capture or image picker callback.
     */
    fun processKartuKeluarga(bitmap: Bitmap) {
        lifecycleScope.launch {
            try {
                showToast("Processing...")

                // Run OCR
                val results = ocrExecutor.processImage(bitmap)

                if (results.isEmpty()) {
                    showToast("No text detected")
                    return@launch
                }

                // Log all detected texts
                Log.i(TAG, "Detected ${results.size} text regions:")
                results.forEach { result ->
                    Log.i(TAG, "  [${result.rowIndex},${result.columnIndex}] ${result.text}")
                }

                // Extract structured data
                val tableSorter = TableSorter()

                // Get key-value pairs (header info)
                val keyValuePairs = tableSorter.extractKeyValuePairs(results)
                Log.i(TAG, "\nExtracted fields:")
                keyValuePairs.forEach { (key, value) ->
                    Log.i(TAG, "  $key: $value")
                }

                // Get family members (table data)
                val familyMembers = tableSorter.extractFamilyMembers(results)
                Log.i(TAG, "\nFamily members (${familyMembers.size}):")
                familyMembers.forEachIndexed { index, member ->
                    Log.i(TAG, "  ${index + 1}. ${member.nama} (NIK: ${member.nik})")
                }

                // Create structured data object
                val kkData = KartuKeluargaData(
                    noKK = keyValuePairs["No. KK"] ?: keyValuePairs["Nomor KK"] ?: "",
                    namaKepalaKeluarga = keyValuePairs["Nama Kepala Keluarga"] ?: "",
                    alamat = keyValuePairs["Alamat"] ?: "",
                    rtRw = keyValuePairs["RT/RW"] ?: "",
                    kelurahan = keyValuePairs["Desa/Kelurahan"] ?: "",
                    kecamatan = keyValuePairs["Kecamatan"] ?: "",
                    kabupatenKota = keyValuePairs["Kabupaten/Kota"] ?: "",
                    provinsi = keyValuePairs["Provinsi"] ?: "",
                    kodePos = keyValuePairs["Kode Pos"] ?: "",
                    familyMembers = familyMembers
                )

                // Display or save results
                displayResults(kkData)

            } catch (e: Exception) {
                Log.e(TAG, "OCR processing failed", e)
                showToast("Error: ${e.message}")
            }
        }
    }

    /**
     * Example: Process image from assets for testing.
     */
    fun processTestImage() {
        lifecycleScope.launch {
            try {
                val bitmap = withContext(Dispatchers.IO) {
                    assets.open("test_kk.jpg").use { inputStream ->
                        BitmapFactory.decodeStream(inputStream)
                    }
                }

                processKartuKeluarga(bitmap)

            } catch (e: Exception) {
                Log.e(TAG, "Failed to load test image", e)
            }
        }
    }

    private fun displayResults(data: KartuKeluargaData) {
        val summary = buildString {
            appendLine("=== Kartu Keluarga ===")
            appendLine("No. KK: ${data.noKK}")
            appendLine("Kepala Keluarga: ${data.namaKepalaKeluarga}")
            appendLine("Alamat: ${data.alamat}")
            appendLine("Provinsi: ${data.provinsi}")
            appendLine()
            appendLine("Anggota Keluarga (${data.familyMembers.size}):")
            data.familyMembers.forEach { member ->
                appendLine("  - ${member.nama}")
                appendLine("    NIK: ${member.nik}")
                appendLine("    TTL: ${member.tempatLahir}, ${member.tanggalLahir}")
            }
        }

        Log.i(TAG, summary)
        showToast("Found ${data.familyMembers.size} family members")
    }

    private suspend fun showToast(message: String) {
        withContext(Dispatchers.Main) {
            Toast.makeText(applicationContext, message, Toast.LENGTH_SHORT).show()
        }
    }

    override fun onDestroy() {
        super.onDestroy()

        // Release ONNX Runtime resources
        if (::ocrExecutor.isInitialized) {
            ocrExecutor.close()
        }
    }
}

/**
 * Extension function to process Bitmap with timeout.
 */
suspend fun OCRModelExecutor.processWithTimeout(
    bitmap: Bitmap,
    timeoutMs: Long = 30000
): List<OCRResult> = kotlinx.coroutines.withTimeoutOrNull(timeoutMs) {
    processImage(bitmap)
} ?: emptyList()
