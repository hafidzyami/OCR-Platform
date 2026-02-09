package com.example.ocrapp

import java.nio.FloatBuffer

/**
 * Text Recognizer with CTC (Connectionist Temporal Classification) Decoding.
 *
 * Converts the softmax output from PP-OCRv5 recognition model
 * into readable text using greedy CTC decoding.
 */
class TextRecognizer(private val vocabulary: List<String>) {

    companion object {
        private const val BLANK_INDEX = 0 // CTC blank token
    }

    /**
     * Decode the recognition model output to text.
     *
     * @param outputData Float buffer containing softmax probabilities [1, seq_len, vocab_size]
     * @param seqLen Sequence length (time steps)
     * @param vocabSize Vocabulary size
     * @return Decoded text string
     */
    fun decode(outputData: FloatBuffer, seqLen: Int, vocabSize: Int): String {
        outputData.rewind()

        // Greedy CTC decoding
        val indices = mutableListOf<Int>()
        var prevIndex = BLANK_INDEX

        for (t in 0 until seqLen) {
            // Find argmax for this time step
            var maxProb = Float.MIN_VALUE
            var maxIndex = 0

            for (v in 0 until vocabSize) {
                val prob = outputData.get()
                if (prob > maxProb) {
                    maxProb = prob
                    maxIndex = v
                }
            }

            // CTC decoding: skip blanks and repeated characters
            if (maxIndex != BLANK_INDEX && maxIndex != prevIndex) {
                indices.add(maxIndex)
            }

            prevIndex = maxIndex
        }

        // Convert indices to characters
        val result = StringBuilder()
        for (index in indices) {
            if (index in vocabulary.indices) {
                result.append(vocabulary[index])
            }
        }

        return result.toString().trim()
    }

    /**
     * Beam search CTC decoding for better accuracy (optional, slower).
     *
     * @param outputData Float buffer containing softmax probabilities
     * @param seqLen Sequence length
     * @param vocabSize Vocabulary size
     * @param beamWidth Number of beams to maintain
     * @return Decoded text string
     */
    fun decodeBeamSearch(
        outputData: FloatBuffer,
        seqLen: Int,
        vocabSize: Int,
        beamWidth: Int = 5
    ): String {
        outputData.rewind()

        // Read all probabilities into a 2D array for easier access
        val probs = Array(seqLen) { FloatArray(vocabSize) }
        for (t in 0 until seqLen) {
            for (v in 0 until vocabSize) {
                probs[t][v] = outputData.get()
            }
        }

        // Beam search state: (prefix, probability, last_char)
        data class BeamState(
            val prefix: List<Int>,
            val prob: Float,
            val lastChar: Int
        )

        var beams = listOf(BeamState(emptyList(), 1.0f, BLANK_INDEX))

        for (t in 0 until seqLen) {
            val candidates = mutableListOf<BeamState>()

            for (beam in beams) {
                for (v in 0 until vocabSize) {
                    val newProb = beam.prob * probs[t][v]

                    val newPrefix = when {
                        v == BLANK_INDEX -> beam.prefix
                        v == beam.lastChar -> beam.prefix
                        else -> beam.prefix + v
                    }

                    candidates.add(BeamState(newPrefix, newProb, v))
                }
            }

            // Merge beams with same prefix
            val merged = candidates
                .groupBy { it.prefix }
                .map { (prefix, states) ->
                    BeamState(
                        prefix,
                        states.maxOf { it.prob },
                        states.maxByOrNull { it.prob }?.lastChar ?: BLANK_INDEX
                    )
                }
                .sortedByDescending { it.prob }
                .take(beamWidth)

            beams = merged
        }

        // Get best beam
        val bestBeam = beams.maxByOrNull { it.prob } ?: return ""

        // Convert to text
        val result = StringBuilder()
        for (index in bestBeam.prefix) {
            if (index in vocabulary.indices) {
                result.append(vocabulary[index])
            }
        }

        return result.toString().trim()
    }

    /**
     * Get confidence scores for each character in the decoded text.
     */
    fun decodeWithConfidence(
        outputData: FloatBuffer,
        seqLen: Int,
        vocabSize: Int
    ): Pair<String, List<Float>> {
        outputData.rewind()

        val indices = mutableListOf<Int>()
        val confidences = mutableListOf<Float>()
        var prevIndex = BLANK_INDEX

        for (t in 0 until seqLen) {
            var maxProb = Float.MIN_VALUE
            var maxIndex = 0

            for (v in 0 until vocabSize) {
                val prob = outputData.get()
                if (prob > maxProb) {
                    maxProb = prob
                    maxIndex = v
                }
            }

            if (maxIndex != BLANK_INDEX && maxIndex != prevIndex) {
                indices.add(maxIndex)
                confidences.add(maxProb)
            }

            prevIndex = maxIndex
        }

        val result = StringBuilder()
        for (index in indices) {
            if (index in vocabulary.indices) {
                result.append(vocabulary[index])
            }
        }

        return Pair(result.toString().trim(), confidences)
    }
}
