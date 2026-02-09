import Foundation

/// Text Recognition Decoder with CTC (Connectionist Temporal Classification).
///
/// Converts the softmax output from PP-OCRv5 recognition model
/// into readable text using greedy CTC decoding.
public final class TextRecognitionDecoder {

    private let vocabulary: [String]
    private let blankIndex = 0 // CTC blank token

    public init(vocabulary: [String]) {
        self.vocabulary = vocabulary
    }

    /// Decode the recognition model output to text using greedy CTC decoding.
    ///
    /// - Parameters:
    ///   - outputData: Data containing softmax probabilities [1, seq_len, vocab_size]
    ///   - seqLen: Sequence length (time steps)
    ///   - vocabSize: Vocabulary size
    /// - Returns: Decoded text string
    public func decode(outputData: Data, seqLen: Int, vocabSize: Int) -> String {
        // Convert Data to Float array
        let floatCount = outputData.count / MemoryLayout<Float>.size
        var probs = [Float](repeating: 0, count: floatCount)
        _ = probs.withUnsafeMutableBytes { ptr in
            outputData.copyBytes(to: ptr)
        }

        // Greedy CTC decoding
        var indices: [Int] = []
        var prevIndex = blankIndex

        for t in 0..<seqLen {
            // Find argmax for this time step
            var maxProb: Float = -.greatestFiniteMagnitude
            var maxIndex = 0

            for v in 0..<vocabSize {
                let prob = probs[t * vocabSize + v]
                if prob > maxProb {
                    maxProb = prob
                    maxIndex = v
                }
            }

            // CTC decoding: skip blanks and repeated characters
            if maxIndex != blankIndex && maxIndex != prevIndex {
                indices.append(maxIndex)
            }

            prevIndex = maxIndex
        }

        // Convert indices to characters
        var result = ""
        for index in indices {
            if index < vocabulary.count {
                result += vocabulary[index]
            }
        }

        return result.trimmingCharacters(in: .whitespaces)
    }

    /// Decode with confidence scores for each character.
    ///
    /// - Parameters:
    ///   - outputData: Data containing softmax probabilities
    ///   - seqLen: Sequence length
    ///   - vocabSize: Vocabulary size
    /// - Returns: Tuple of (decoded text, confidence scores per character)
    public func decodeWithConfidence(
        outputData: Data,
        seqLen: Int,
        vocabSize: Int
    ) -> (String, [Float]) {

        let floatCount = outputData.count / MemoryLayout<Float>.size
        var probs = [Float](repeating: 0, count: floatCount)
        _ = probs.withUnsafeMutableBytes { ptr in
            outputData.copyBytes(to: ptr)
        }

        var indices: [Int] = []
        var confidences: [Float] = []
        var prevIndex = blankIndex

        for t in 0..<seqLen {
            var maxProb: Float = -.greatestFiniteMagnitude
            var maxIndex = 0

            for v in 0..<vocabSize {
                let prob = probs[t * vocabSize + v]
                if prob > maxProb {
                    maxProb = prob
                    maxIndex = v
                }
            }

            if maxIndex != blankIndex && maxIndex != prevIndex {
                indices.append(maxIndex)
                confidences.append(maxProb)
            }

            prevIndex = maxIndex
        }

        var result = ""
        for index in indices {
            if index < vocabulary.count {
                result += vocabulary[index]
            }
        }

        return (result.trimmingCharacters(in: .whitespaces), confidences)
    }

    /// Beam search CTC decoding for better accuracy (optional, slower).
    ///
    /// - Parameters:
    ///   - outputData: Data containing softmax probabilities
    ///   - seqLen: Sequence length
    ///   - vocabSize: Vocabulary size
    ///   - beamWidth: Number of beams to maintain
    /// - Returns: Decoded text string
    public func decodeBeamSearch(
        outputData: Data,
        seqLen: Int,
        vocabSize: Int,
        beamWidth: Int = 5
    ) -> String {

        let floatCount = outputData.count / MemoryLayout<Float>.size
        var probs = [Float](repeating: 0, count: floatCount)
        _ = probs.withUnsafeMutableBytes { ptr in
            outputData.copyBytes(to: ptr)
        }

        // Beam state: (prefix indices, probability, last character index)
        struct BeamState: Hashable {
            let prefix: [Int]
            let prob: Float
            let lastChar: Int

            func hash(into hasher: inout Hasher) {
                hasher.combine(prefix)
            }

            static func == (lhs: BeamState, rhs: BeamState) -> Bool {
                return lhs.prefix == rhs.prefix
            }
        }

        var beams: [BeamState] = [BeamState(prefix: [], prob: 1.0, lastChar: blankIndex)]

        for t in 0..<seqLen {
            var candidates: [BeamState] = []

            for beam in beams {
                for v in 0..<vocabSize {
                    let newProb = beam.prob * probs[t * vocabSize + v]

                    let newPrefix: [Int]
                    if v == blankIndex {
                        newPrefix = beam.prefix
                    } else if v == beam.lastChar {
                        newPrefix = beam.prefix
                    } else {
                        newPrefix = beam.prefix + [v]
                    }

                    candidates.append(BeamState(
                        prefix: newPrefix,
                        prob: newProb,
                        lastChar: v
                    ))
                }
            }

            // Merge and prune
            var merged: [Array<Int>: BeamState] = [:]
            for candidate in candidates {
                if let existing = merged[candidate.prefix] {
                    if candidate.prob > existing.prob {
                        merged[candidate.prefix] = candidate
                    }
                } else {
                    merged[candidate.prefix] = candidate
                }
            }

            beams = Array(merged.values)
                .sorted { $0.prob > $1.prob }
                .prefix(beamWidth)
                .map { $0 }
        }

        // Get best beam
        guard let bestBeam = beams.max(by: { $0.prob < $1.prob }) else {
            return ""
        }

        // Convert to text
        var result = ""
        for index in bestBeam.prefix {
            if index < vocabulary.count {
                result += vocabulary[index]
            }
        }

        return result.trimmingCharacters(in: .whitespaces)
    }
}
