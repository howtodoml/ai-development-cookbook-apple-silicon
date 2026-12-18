// Answer questions about a folder of documents from Swift, with nothing leaving the Mac.
//
// Swift counterpart of ask_folder.py. It splits Markdown files into passages, finds the
// ones that fit the question by shared words and by meaning, and gives them to a local
// model, which has to name the passage it used.
//
// Usage:
//   AskFolder <folder> --model <model> --ask "When does the lease end?" [options]
//   AskFolder <folder> --questions <questions.json> --out <answers.json> [--model <model>]
//       [options]
//
//   --search words, meaning or both   how to find passages (both)
//   --top 12                          how many to give the model (6)
//   --skip 09-,LICENSE                leave out files with one of these in their path
//   --prefill-step-size 2048          how many tokens of the prompt to read at a time
//
//   The questions are a JSON list of strings. ask_folder.py --write makes one, and its
//   --score option scores the file that --out writes. Without --model, only the search runs.
//
// Written against mlx-swift-lm 3.33.0. Build it with xcodebuild, because swift build
// can't compile MLX's Metal code.

import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

let rules = """
    Answer the question using only the numbered passages above.
    Reply with one short sentence, then the number of the passage you used in square brackets, like [3].
    If the passages don't contain the answer, reply with exactly: Not in these documents.
    """

struct RunError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

/// One question in the output file. Passages are numbered from 0, best first.
struct Outcome: Encodable {
    let question: String
    let ranking: [Int]
    var answer: String?
    var promptTokens: Int?
    var waitS: Double?
}

struct OutputFile: Encodable {
    let corpus, search: String
    let model: String?
    let top: Int
    let searchReadyS, peakGb: Double
    let rows: [Outcome]
}

struct Search {
    var words: WordSearch?
    var meaning: MeaningSearch?

    init(_ kind: String, _ passages: [Passage]) async throws {
        if kind != "meaning" { words = WordSearch(passages) }
        if kind != "words" { meaning = try await MeaningSearch(passages) }
    }

    func rank(_ question: String) async throws -> [Int] {
        let byWords = words?.rank(question)
        let byMeaning = try await meaning?.rank(question)
        guard let byWords else { return byMeaning ?? [] }
        guard let byMeaning else { return byWords }
        return Ranking.merge(byWords, byMeaning)
    }
}

struct Reply {
    var text = ""
    var promptTokens = 0
    var firstToken: ContinuousClock.Instant?
}

/// Asks the model. Temperature 0 always takes the likeliest token.
func answer(
    _ question: String, from passages: [Passage], with model: ModelContainer, stepSize: Int
) async throws -> Reply {
    let numbered = passages.enumerated().map { "[\($0 + 1)] \($1.place)\n\($1.text)" }
    let prompt = numbered.joined(separator: "\n\n") + "\n\n\(rules)\n\nQuestion: \(question)"
    let input = try await model.prepare(
        input: UserInput(prompt: prompt, additionalContext: ["enable_thinking": false]))
    let parts = try await model.generate(
        input: input,
        parameters: GenerateParameters(
            maxTokens: 120, temperature: 0, prefill: PrefillParameters(stepSize: stepSize)))
    var reply = Reply()
    for await part in parts {
        switch part {
        case .chunk(let text):
            reply.firstToken = reply.firstToken ?? .now
            reply.text += text
        case .info(let info):
            reply.promptTokens = info.promptTokenCount
        default:
            break
        }
    }
    reply.text = reply.text.trimmingCharacters(in: .whitespacesAndNewlines)
    return reply
}

@main
struct AskFolder {
    static let usage = """
        usage: AskFolder <folder> --model <model> --ask "<question>" [options]
               AskFolder <folder> --questions <questions.json> --out <answers.json>
                   [--model <model>] [options]
        options: [--search words|meaning|both] [--top 6] [--skip 09-,LICENSE]
                 [--prefill-step-size 2048]
        """

    static func main() async {
        do {
            try await run(Array(CommandLine.arguments.dropFirst()))
        } catch {
            print("error: \(error)")
            exit(1)
        }
    }

    static func run(_ arguments: [String]) async throws {
        let names = ["--model", "--ask", "--questions", "--out", "--search", "--top", "--skip",
                     "--prefill-step-size"]
        var given = ["--search": "both", "--top": "6", "--prefill-step-size": "2048"]
        var rest = arguments[...]
        guard let folder = rest.popFirst(), !folder.hasPrefix("--") else { throw RunError(usage) }
        while let name = rest.popFirst() {
            guard names.contains(name), let value = rest.popFirst() else { throw RunError(usage) }
            given[name] = value
        }
        guard let kind = given["--search"], ["words", "meaning", "both"].contains(kind),
              let top = given["--top"].flatMap({ Int($0) }), top > 0,
              let stepSize = given["--prefill-step-size"].flatMap({ Int($0) }), stepSize > 0,
              given["--ask"] != nil && given["--model"] != nil
                || given["--questions"] != nil && given["--out"] != nil
        else { throw RunError(usage) }

        let skip = given["--skip"].map { $0.split(separator: ",").map(String.init) } ?? []
        let passages = try Passages.read(file(folder).resolvingSymlinksInPath(), skip: skip)
        guard !passages.isEmpty else { throw RunError("no Markdown files in \(folder)") }
        let corpus = Passages.fingerprint(passages)
        print("\(passages.count) passages, fingerprint \(corpus)")

        let clock = ContinuousClock()
        var start = clock.now
        let search = try await Search(kind, passages)
        let ready = (clock.now - start) / .seconds(1)
        print("search ready in \(String(format: "%.2f", ready)) s")

        // Uses the same download folder as the Python tools.
        var model: ModelContainer?
        if let name = given["--model"] {
            model = try await #huggingFaceLoadModelContainer(
                configuration: ModelConfiguration(id: name))
        }

        if let question = given["--ask"], let model {
            start = clock.now
            let order = try await search.rank(question).prefix(top)
            let reply = try await answer(
                question, from: order.map { passages[$0] }, with: model, stepSize: stepSize)
            let wait = ((reply.firstToken ?? clock.now) - start) / .seconds(1)
            print("\n\(reply.text)\n")
            print("first token after \(String(format: "%.1f", wait)) s. Passages:")
            for (n, i) in order.enumerated() { print("[\(n + 1)] \(passages[i].place)") }
            return
        }

        guard let path = given["--questions"], let out = given["--out"] else { return }
        let questions = try JSONDecoder().decode([String].self, from: Data(contentsOf: file(path)))
        if let model {  // warm-up
            _ = try await answer(
                "What is this about?", from: [passages[0]], with: model, stepSize: stepSize)
        }
        var rows: [Outcome] = []
        for question in questions {
            start = clock.now
            var row = Outcome(question: question, ranking: try await search.rank(question))
            if let model {
                let reply = try await answer(
                    question, from: row.ranking.prefix(top).map { passages[$0] }, with: model,
                    stepSize: stepSize)
                row.answer = reply.text
                row.promptTokens = reply.promptTokens
                row.waitS = ((reply.firstToken ?? clock.now) - start) / .seconds(1)
            }
            rows.append(row)
        }
        let result = OutputFile(
            corpus: corpus, search: kind, model: given["--model"], top: top, searchReadyS: ready,
            peakGb: Double(Memory.peakMemory) / 1e9, rows: rows)
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(result).write(to: file(out))
        print("\(rows.count) questions written to \(out)")
    }

    static func file(_ path: String) -> URL {
        URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
    }
}
