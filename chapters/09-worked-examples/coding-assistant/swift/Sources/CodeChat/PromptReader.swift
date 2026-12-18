// Reads prompts into a model's cache, and reuses what it has already read.
//
// After an edit, the cache has to go back to the last token before the change. Most
// layers can: they keep something for every token, and dropping the newest is easy.
// The layers of a hybrid model that keep a small running state can't. For those, this
// saves a copy every so often while it reads, and goes back to the nearest copy.

import MLX
import MLXLMCommon

final class PromptReader {
    /// How many tokens to read at a time. A copy is saved after each step.
    static let step = 2048
    /// The last copy is saved this far from the end. The final few tokens of a prompt can
    /// be different in the next turn, even if nothing was edited.
    static let tail = 16

    private struct SavedPoint {
        let count: Int
        /// Copies of the layers that can't be wound back, by layer number.
        let layers: [Int: any KVCache]
    }

    private let model: any LanguageModel
    private let parameters: GenerateParameters
    private var cache: [any KVCache] = []
    private var points: [SavedPoint] = []
    /// Every token in the cache, in order.
    private(set) var tokens: [Int] = []

    init(_ model: any LanguageModel, parameters: GenerateParameters) {
        self.model = model
        self.parameters = parameters
    }

    /// Reads a prompt, and returns what generates the answer and how many tokens were reused.
    func read(_ prompt: [Int]) throws -> (answer: TokenIterator, reused: Int) {
        let same = zip(tokens, prompt).prefix { $0 == $1 }.count
        try goBack(to: min(same, prompt.count - 1))
        let reused = tokens.count

        while tokens.count < prompt.count - Self.tail {
            let end = min(tokens.count + Self.step, prompt.count - Self.tail)
            let next = Array(prompt[tokens.count..<end])
            _ = model(LMInput.Text(tokens: MLXArray(next, [1, next.count])),
                      cache: cache, state: nil)
            eval(cache)
            Memory.clearCache()
            tokens = Array(prompt[..<end])
            save()
        }
        let rest = LMInput(tokens: MLXArray(Array(prompt[tokens.count...])))
        tokens = prompt
        return (try TokenIterator(input: rest, model: model, cache: cache, parameters: parameters),
                reused)
    }

    /// Call this for every token the answer produces. By then it's in the cache.
    func add(_ token: Int) {
        tokens.append(token)
    }

    private func save() {
        let fixed = cache.indices.filter { !cache[$0].isTrimmable }
        guard !fixed.isEmpty else { return }
        let copies = fixed.map { cache[$0].copy() }
        eval(copies)
        points.append(SavedPoint(
            count: tokens.count, layers: Dictionary(uniqueKeysWithValues: zip(fixed, copies))))
    }

    /// Goes back to the given number of tokens, or to the nearest place before it.
    private func goBack(to wanted: Int) throws {
        if !cache.isEmpty && wanted == tokens.count { return }
        points.removeAll { $0.count > wanted }
        let point = points.last
        let canDropAny = cache.allSatisfy(\.isTrimmable)
        let count = canDropAny ? wanted : point?.count ?? 0
        guard count > 0, !cache.isEmpty else {
            cache = try model.newCache(parameters: parameters)
            points = []
            tokens = []
            return
        }
        for i in cache.indices {
            // Copy again, so the saved one is still there for the next edit.
            if let saved = point?.layers[i] {
                cache[i] = saved.copy()
            } else {
                cache[i].trim(tokens.count - count)
            }
        }
        tokens = Array(tokens[..<count])
    }
}
