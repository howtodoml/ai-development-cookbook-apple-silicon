// Search by meaning: passages whose vectors point the same way as the question's.

import Foundation
import HuggingFace
import MLX
import MLXEmbedders
import MLXHuggingFace
import MLXLMCommon
import Tokenizers

struct MeaningSearch {
    static let model = "BAAI/bge-base-en-v1.5"
    static let questionPrefix = "Represent this sentence for searching relevant passages: "
    /// The most tokens the model can read at once.
    static let maxTokens = 512

    private let embedder: EmbedderModelContainer
    private let vectors: [[Float]]

    init(_ passages: [Passage]) async throws {
        embedder = try await EmbedderModelFactory.shared.loadContainer(
            from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
            configuration: ModelConfiguration(id: Self.model))
        vectors = try await Self.embed(passages.map { $0.place + "\n" + $0.text }, with: embedder)
    }

    func rank(_ question: String) async throws -> [Int] {
        let wanted = try await Self.embed([Self.questionPrefix + question], with: embedder)[0]
        return Ranking.sort(vectors.map { vector in
            zip(vector, wanted).reduce(Float(0)) { $0 + $1.0 * $1.1 }
        })
    }

    /// One vector of length 1 for each text, 16 texts at a time.
    private static func embed(
        _ texts: [String], with embedder: EmbedderModelContainer
    ) async throws -> [[Float]] {
        try await embedder.perform { context in
            var vectors: [[Float]] = []
            for start in stride(from: 0, to: texts.count, by: 16) {
                let batch = texts[start..<min(start + 16, texts.count)].map { text in
                    let tokens = context.tokenizer.encode(text: text, addSpecialTokens: true)
                    // Cut a long text, but keep the token that marks the end.
                    return tokens.count > maxTokens
                        ? Array(tokens.prefix(maxTokens - 1) + tokens.suffix(1)) : tokens
                }
                let longest = batch.map(\.count).max() ?? 0
                let shape = [batch.count, longest]
                let padded = batch.flatMap { $0 + Array(repeating: 0, count: longest - $0.count) }
                let real = batch.flatMap { tokens in
                    (0..<longest).map { $0 < tokens.count ? 1 : 0 }
                }
                let ids = MLXArray(padded, shape)
                let output = context.model(
                    ids, positionIds: nil, tokenTypeIds: MLXArray.zeros(like: ids),
                    attentionMask: MLXArray(real, shape))
                guard let states = output.hiddenStates else {
                    throw RunError("\(model) gave no hidden states")
                }
                // This model's vector is the first token's, as it comes out of the last
                // layer. The package's own pooling would put one more layer on top.
                let first = states[0..., 0, 0...]
                let unit = first / MLXLinalg.norm(first, ord: 2, axis: -1, keepDims: true)
                eval(unit)
                let numbers = unit.asArray(Float.self)
                let size = numbers.count / batch.count
                for i in batch.indices { vectors.append(Array(numbers[i * size..<(i + 1) * size])) }
            }
            return vectors
        }
    }
}
