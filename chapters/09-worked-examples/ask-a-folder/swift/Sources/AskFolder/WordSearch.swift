// Search by shared words, and the rule that merges two rankings. No model needed.

import Foundation

/// BM25: passages that share rare words with the question come first.
struct WordSearch {
    private let k = 1.5, b = 0.75
    private let counts: [[String: Int]]
    private let lengths: [Double]
    private let mean: Double
    private let rarity: [String: Double]

    init(_ passages: [Passage]) {
        let words = passages.map { Self.words(in: $0.place + " " + $0.text) }
        counts = words.map { $0.reduce(into: [:]) { $0[$1, default: 0] += 1 } }
        lengths = words.map { Double($0.count) }
        mean = lengths.reduce(0, +) / Double(lengths.count)
        var seen: [String: Double] = [:]
        for word in counts.flatMap(\.keys) { seen[word, default: 0] += 1 }
        let total = Double(passages.count)
        rarity = seen.mapValues { log(1 + (total - $0 + 0.5) / ($0 + 0.5)) }
    }

    /// Runs of a to z and 0 to 9. A number keeps its decimal part, so 4.5 is one word.
    static func words(in text: String) -> [String] {
        let bytes = Array(text.lowercased().utf8)
        func isDigit(_ i: Int) -> Bool { i < bytes.count && (48...57).contains(bytes[i]) }
        func isPart(_ i: Int) -> Bool {
            isDigit(i) || i < bytes.count && (97...122).contains(bytes[i])
        }
        var words: [String] = []
        var i = 0
        while i < bytes.count {
            guard isPart(i) else { i += 1; continue }
            let start = i
            while isPart(i) { i += 1 }
            if i < bytes.count, bytes[i] == 46, isDigit(i + 1) {
                i += 1
                while isDigit(i) { i += 1 }
            }
            words.append(String(decoding: bytes[start..<i], as: UTF8.self))
        }
        return words
    }

    func rank(_ question: String) -> [Int] {
        // Sorted, so the sum is always added up in the same order.
        let words = Set(Self.words(in: question)).filter { rarity[$0] != nil }.sorted()
        return Ranking.sort(counts.indices.map { i in
            let size = lengths[i] / mean
            return words.reduce(0.0) { sum, word in
                let count = Double(counts[i][word] ?? 0)
                let weight = count * (k + 1) / (count + k * (1 - b + b * size))
                return sum + (rarity[word] ?? 0) * weight
            }
        })
    }
}

enum Ranking {
    /// Passage numbers, best score first. The earlier passage wins a tie.
    static func sort<Score: Comparable>(_ scores: [Score]) -> [Int] {
        scores.indices.sorted { scores[$0] == scores[$1] ? $0 < $1 : scores[$0] > scores[$1] }
    }

    /// Merges two rankings by position, so their scores never need to be compared.
    /// The first ranking wins a tie.
    static func merge(_ first: [Int], _ second: [Int]) -> [Int] {
        var total = [Double](repeating: 0, count: first.count)
        for ranking in [first, second] {
            for (place, i) in ranking.enumerated() { total[i] += 1 / Double(60 + place) }
        }
        return sort(first.map { total[$0] }).map { first[$0] }
    }
}
