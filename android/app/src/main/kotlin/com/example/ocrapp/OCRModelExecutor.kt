package com.example.ocrapp

import ai.onnxruntime.*
import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer

/**
 * PP-OCRv5 Mobile ONNX Runtime Executor for Android
 *
 * This class handles text detection and recognition using ONNX Runtime.
 * Sessions are reused to avoid reloading models on every inference.
 *
 * Usage:
 * ```kotlin
 * val executor = OCRModelExecutor(context)
 * executor.initialize()
 * val results = executor.processImage(bitmap)
 * executor.close()
 * ```
 */
class OCRModelExecutor(private val context: Context) : AutoCloseable {

    companion object {
        // PP-OCRv5 Normalization parameters (ImageNet statistics)
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f) // RGB
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)  // RGB
        private const val SCALE = 1.0f / 255.0f

        // Detection parameters (model input: [1, 3, 960, 960] fixed)
        private const val DET_INPUT_SIZE = 960
        private const val DET_THRESH = 0.3f
        private const val DET_BOX_THRESH = 0.6f
        private const val DET_UNCLIP_RATIO = 1.5f

        // Recognition parameters (model input: [1, 3, 48, 320])
        private const val REC_IMAGE_HEIGHT = 48
        private const val REC_IMAGE_WIDTH = 320

        // Model files (from AXERA-TECH/PPOCR_v5)
        private const val DET_MODEL_NAME = "det_mobile.onnx"
        private const val REC_MODEL_NAME = "rec_mobile.onnx"
        private const val VOCAB_NAME = "ppocrv5_dict.txt"
    }

    // ONNX Runtime components - reused across inferences
    private var ortEnvironment: OrtEnvironment? = null
    private var detSession: OrtSession? = null
    private var recSession: OrtSession? = null

    // Vocabulary for text recognition
    private lateinit var vocabulary: List<String>

    // Post-processors
    private lateinit var dbNetPostProcessor: DBNetPostProcessor
    private lateinit var textRecognizer: TextRecognizer
    private lateinit var tableSorter: TableSorter

    /**
     * Initialize ONNX Runtime sessions and load vocabulary.
     * Call this once during app startup or Activity onCreate.
     */
    suspend fun initialize() = withContext(Dispatchers.IO) {
        // Create ONNX Runtime environment (singleton pattern)
        ortEnvironment = OrtEnvironment.getEnvironment()

        // Configure session options for mobile optimization
        val sessionOptions = OrtSession.SessionOptions().apply {
            // Use NNAPI for hardware acceleration on Android
            try {
                addNnapi()
            } catch (e: Exception) {
                // NNAPI not available, fall back to CPU
            }

            // Optimize for mobile
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(4)
        }

        // Load models from assets
        val detModelPath = copyAssetToCache(DET_MODEL_NAME)
        val recModelPath = copyAssetToCache(REC_MODEL_NAME)

        // Create sessions (reused across inferences)
        detSession = ortEnvironment?.createSession(detModelPath, sessionOptions)
        recSession = ortEnvironment?.createSession(recModelPath, sessionOptions)

        // Load vocabulary
        vocabulary = loadVocabulary()

        // Initialize post-processors
        dbNetPostProcessor = DBNetPostProcessor(
            thresh = DET_THRESH,
            boxThresh = DET_BOX_THRESH,
            unclipRatio = DET_UNCLIP_RATIO
        )
        textRecognizer = TextRecognizer(vocabulary)
        tableSorter = TableSorter()
    }

    /**
     * Process an image and return OCR results.
     *
     * @param bitmap Input image (should be the cropped Kartu Keluarga)
     * @return List of OCRResult containing text and bounding boxes, sorted by table structure
     */
    suspend fun processImage(bitmap: Bitmap): List<OCRResult> = withContext(Dispatchers.Default) {
        requireNotNull(detSession) { "Call initialize() before processing" }
        requireNotNull(recSession) { "Call initialize() before processing" }

        // Step 1: Text Detection
        val detections = detectText(bitmap)

        if (detections.isEmpty()) {
            return@withContext emptyList()
        }

        // Step 2: Text Recognition for each detected region
        val ocrResults = mutableListOf<OCRResult>()

        for (box in detections) {
            // Crop text region from original image
            val croppedBitmap = cropTextRegion(bitmap, box)

            // Recognize text
            val text = recognizeText(croppedBitmap)

            if (text.isNotBlank()) {
                ocrResults.add(OCRResult(
                    text = text,
                    boundingBox = box,
                    confidence = box.confidence
                ))
            }

            croppedBitmap.recycle()
        }

        // Step 3: Sort results into table rows and columns
        return@withContext tableSorter.sortIntoTable(ocrResults)
    }

    /**
     * Detect text regions in the image using PP-OCRv5 detection model.
     */
    private fun detectText(bitmap: Bitmap): List<TextBox> {
        val session = detSession ?: return emptyList()
        val env = ortEnvironment ?: return emptyList()

        // Resize maintaining aspect ratio (PP-OCRv5 dynamic shape)
        val (resizedBitmap, scale) = resizeForDetection(bitmap)

        // Preprocess: Convert to normalized tensor [1, 3, H, W]
        val inputTensor = preprocessForDetection(resizedBitmap, env)

        // Run inference
        val inputName = session.inputNames.first()
        val inputs = mapOf(inputName to inputTensor)

        val outputs = session.run(inputs)

        // Get output tensor
        val outputTensor = outputs[0] as OnnxTensor
        val outputData = outputTensor.floatBuffer
        val outputShape = outputTensor.info.shape

        // Post-process DBNet output
        val boxes = dbNetPostProcessor.process(
            outputData = outputData,
            outputHeight = outputShape[2].toInt(),
            outputWidth = outputShape[3].toInt(),
            originalWidth = bitmap.width,
            originalHeight = bitmap.height,
            scale = scale
        )

        // Clean up
        inputTensor.close()
        outputs.close()
        if (resizedBitmap != bitmap) {
            resizedBitmap.recycle()
        }

        return boxes
    }

    /**
     * Recognize text from a cropped text region.
     */
    private fun recognizeText(bitmap: Bitmap): String {
        val session = recSession ?: return ""
        val env = ortEnvironment ?: return ""

        // Resize to recognition input size [3, 32, 320]
        val resizedBitmap = resizeForRecognition(bitmap)

        // Preprocess
        val inputTensor = preprocessForRecognition(resizedBitmap, env)

        // Run inference
        val inputName = session.inputNames.first()
        val inputs = mapOf(inputName to inputTensor)

        val outputs = session.run(inputs)

        // Get output tensor [1, seq_len, vocab_size]
        val outputTensor = outputs[0] as OnnxTensor
        val outputData = outputTensor.floatBuffer
        val outputShape = outputTensor.info.shape

        // Decode using CTC
        val text = textRecognizer.decode(
            outputData = outputData,
            seqLen = outputShape[1].toInt(),
            vocabSize = outputShape[2].toInt()
        )

        // Clean up
        inputTensor.close()
        outputs.close()
        resizedBitmap.recycle()

        return text
    }

    /**
     * Resize image for detection to fixed 960x960 input.
     * Model expects [1, 3, 960, 960] tensor.
     */
    private fun resizeForDetection(bitmap: Bitmap): Pair<Bitmap, Float> {
        val maxSide = maxOf(bitmap.width, bitmap.height)

        // Calculate scale to fit in 960x960
        val scale = DET_INPUT_SIZE.toFloat() / maxSide
        val newWidth = (bitmap.width * scale).toInt()
        val newHeight = (bitmap.height * scale).toInt()

        // Resize maintaining aspect ratio
        val resized = Bitmap.createScaledBitmap(bitmap, newWidth, newHeight, true)

        // Create 960x960 canvas and paste resized image
        val canvas960 = Bitmap.createBitmap(DET_INPUT_SIZE, DET_INPUT_SIZE, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(canvas960)
        canvas.drawBitmap(resized, 0f, 0f, null)

        if (resized != bitmap) {
            resized.recycle()
        }

        return Pair(canvas960, scale)
    }

    /**
     * Resize image for recognition to [48, 320] (model input shape).
     */
    private fun resizeForRecognition(bitmap: Bitmap): Bitmap {
        val aspectRatio = bitmap.width.toFloat() / bitmap.height
        val targetWidth = minOf(REC_IMAGE_WIDTH, (REC_IMAGE_HEIGHT * aspectRatio).toInt())

        val resized = Bitmap.createScaledBitmap(bitmap, targetWidth, REC_IMAGE_HEIGHT, true)

        // Pad to fixed width if necessary
        return if (targetWidth == REC_IMAGE_WIDTH) {
            resized
        } else {
            val padded = Bitmap.createBitmap(REC_IMAGE_WIDTH, REC_IMAGE_HEIGHT, Bitmap.Config.ARGB_8888)
            val canvas = android.graphics.Canvas(padded)
            canvas.drawBitmap(resized, 0f, 0f, null)
            resized.recycle()
            padded
        }
    }

    /**
     * Preprocess bitmap for detection model.
     * Converts to normalized float tensor in CHW format.
     */
    private fun preprocessForDetection(bitmap: Bitmap, env: OrtEnvironment): OnnxTensor {
        val width = bitmap.width
        val height = bitmap.height
        val pixels = IntArray(width * height)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)

        // Create float buffer for [1, 3, H, W]
        val floatBuffer = FloatBuffer.allocate(3 * height * width)

        // Convert to CHW format with normalization (BGR order for PaddleOCR)
        for (c in 0 until 3) {
            for (y in 0 until height) {
                for (x in 0 until width) {
                    val pixel = pixels[y * width + x]

                    // Extract channel (BGR order: 2=R, 1=G, 0=B maps to index)
                    val channelValue = when (c) {
                        0 -> (pixel shr 16) and 0xFF // R -> B channel position
                        1 -> (pixel shr 8) and 0xFF  // G -> G channel position
                        2 -> pixel and 0xFF          // B -> R channel position
                        else -> 0
                    }

                    // Normalize: ((pixel / 255) - mean) / std
                    val normalized = ((channelValue * SCALE) - MEAN[c]) / STD[c]
                    floatBuffer.put(normalized)
                }
            }
        }

        floatBuffer.rewind()

        return OnnxTensor.createTensor(
            env,
            floatBuffer,
            longArrayOf(1, 3, height.toLong(), width.toLong())
        )
    }

    /**
     * Preprocess bitmap for recognition model.
     */
    private fun preprocessForRecognition(bitmap: Bitmap, env: OrtEnvironment): OnnxTensor {
        val width = bitmap.width
        val height = bitmap.height
        val pixels = IntArray(width * height)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)

        val floatBuffer = FloatBuffer.allocate(3 * height * width)

        // Convert to CHW format with normalization (BGR order)
        for (c in 0 until 3) {
            for (y in 0 until height) {
                for (x in 0 until width) {
                    val pixel = pixels[y * width + x]

                    val channelValue = when (c) {
                        0 -> (pixel shr 16) and 0xFF
                        1 -> (pixel shr 8) and 0xFF
                        2 -> pixel and 0xFF
                        else -> 0
                    }

                    val normalized = ((channelValue * SCALE) - MEAN[c]) / STD[c]
                    floatBuffer.put(normalized)
                }
            }
        }

        floatBuffer.rewind()

        return OnnxTensor.createTensor(
            env,
            floatBuffer,
            longArrayOf(1, 3, height.toLong(), width.toLong())
        )
    }

    /**
     * Crop text region from original image based on bounding box.
     */
    private fun cropTextRegion(bitmap: Bitmap, box: TextBox): Bitmap {
        val rect = box.toRect(bitmap.width, bitmap.height)

        // Ensure bounds are valid
        val left = maxOf(0, rect.left.toInt())
        val top = maxOf(0, rect.top.toInt())
        val right = minOf(bitmap.width, rect.right.toInt())
        val bottom = minOf(bitmap.height, rect.bottom.toInt())

        val width = maxOf(1, right - left)
        val height = maxOf(1, bottom - top)

        return Bitmap.createBitmap(bitmap, left, top, width, height)
    }

    /**
     * Copy asset file to cache directory for ONNX Runtime loading.
     */
    private fun copyAssetToCache(assetName: String): String {
        val cacheFile = File(context.cacheDir, assetName)

        if (!cacheFile.exists()) {
            context.assets.open(assetName).use { input ->
                FileOutputStream(cacheFile).use { output ->
                    input.copyTo(output)
                }
            }
        }

        return cacheFile.absolutePath
    }

    /**
     * Load vocabulary file for text recognition.
     */
    private fun loadVocabulary(): List<String> {
        val vocab = mutableListOf<String>()
        vocab.add(" ") // Blank token at index 0 for CTC

        context.assets.open(VOCAB_NAME).bufferedReader().useLines { lines ->
            lines.forEach { line ->
                vocab.add(line.trim())
            }
        }

        return vocab
    }

    /**
     * Release all ONNX Runtime resources.
     * Call this when the OCR functionality is no longer needed.
     */
    override fun close() {
        detSession?.close()
        recSession?.close()
        ortEnvironment?.close()

        detSession = null
        recSession = null
        ortEnvironment = null
    }
}

/**
 * Data class representing a detected text region.
 */
data class TextBox(
    val points: List<Pair<Float, Float>>, // 4 corner points
    val confidence: Float
) {
    /**
     * Convert polygon points to axis-aligned bounding rectangle.
     */
    fun toRect(imageWidth: Int, imageHeight: Int): RectF {
        val xs = points.map { it.first }
        val ys = points.map { it.second }

        return RectF(
            xs.minOrNull() ?: 0f,
            ys.minOrNull() ?: 0f,
            xs.maxOrNull() ?: imageWidth.toFloat(),
            ys.maxOrNull() ?: imageHeight.toFloat()
        )
    }

    /**
     * Get center Y coordinate for row grouping.
     */
    fun centerY(): Float {
        return points.map { it.second }.average().toFloat()
    }

    /**
     * Get center X coordinate for column sorting.
     */
    fun centerX(): Float {
        return points.map { it.first }.average().toFloat()
    }

    /**
     * Get approximate height for tolerance calculation.
     */
    fun height(): Float {
        val ys = points.map { it.second }
        return (ys.maxOrNull() ?: 0f) - (ys.minOrNull() ?: 0f)
    }
}

/**
 * Final OCR result containing recognized text and location.
 */
data class OCRResult(
    val text: String,
    val boundingBox: TextBox,
    val confidence: Float,
    var rowIndex: Int = -1,
    var columnIndex: Int = -1
)
