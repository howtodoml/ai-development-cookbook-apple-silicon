// Chat about a code file from Swift, without waiting for the whole file every time.
//
// Type a question and press Return. Change the file in your editor whenever you like: the
// next question uses the new text. Only what changed, and what comes after it, is read again.
//
// Usage:
//   CodeChat <file> --model <model> [--reuse points|session]
//   CodeChat --requests <requests.json> --out <results.json> --model <model> [--reuse ...]
//
//   --reuse points    save places to go back to while reading (the default)
//   --reuse session   leave it to ChatSession from mlx-swift-lm
//
//   code_assistant.py --write makes the requests, and its --score option adds up the
//   file that --out writes.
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

struct RunError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

struct Request: Decodable {
    let file, request, system, question: String
    let lines, maxTokens: Int
    let startsNewChat: Bool
}

/// One line of the output file.
struct Outcome: Encodable {
    let file, request, answer: String
    let lines, promptTokens, reusedTokens: Int
    let waitS, tokS: Double?
}

struct OutputFile: Encodable {
    let model, reuse: String
    let peakGb: Double
    let rows: [Outcome]
}

@main
struct CodeChat {
    static let usage = """
        usage: CodeChat <file> --model <model> [--reuse points|session]
               CodeChat --requests <requests.json> --out <results.json> --model <model>
                   [--reuse points|session]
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
        var given = ["--reuse": "points"]
        var rest = arguments[...]
        var path: String?
        if let first = rest.first, !first.hasPrefix("--") { path = rest.popFirst() }
        while let name = rest.popFirst() {
            guard ["--model", "--requests", "--out", "--reuse"].contains(name),
                  let value = rest.popFirst() else { throw RunError(usage) }
            given[name] = value
        }
        guard let name = given["--model"], let reuse = given["--reuse"],
              ["points", "session"].contains(reuse),
              path != nil || given["--requests"] != nil && given["--out"] != nil
        else { throw RunError(usage) }

        // Uses the same download folder as the Python tools.
        let model = try await #huggingFaceLoadModel(configuration: ModelConfiguration(id: name))
        let chat: any FileChat = reuse == "points" ? SavingChat(model) : SessionChat(model)
        if let path { return try await talk(chat, about: file(path)) }

        guard let requests = given["--requests"], let out = given["--out"] else { return }
        let rows = try await measure(chat, Data(contentsOf: file(requests)))
        let result = OutputFile(
            model: name, reuse: reuse, peakGb: Double(Memory.peakMemory) / 1e9, rows: rows)
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(result).write(to: file(out))
        print("\(rows.count) answers written to \(out)")
    }

    /// Answers questions typed on the command line until there are no more.
    static func talk(_ chat: any FileChat, about url: URL) async throws {
        var lastText: String?
        print("Ask about \(url.lastPathComponent). Press Control-D to stop.")
        while true {
            print("\n> ", terminator: "")
            fflush(nil)
            guard let question = readLine() else { return print() }
            if question.isEmpty { continue }
            let text = try String(contentsOf: url, encoding: .utf8)
            // An edited file starts a new chat, because the old answers were about the old text.
            let isNew = text != lastText
            lastText = text
            let start = ContinuousClock.now
            let reply = try await chat.ask(
                isNew ? "```\(url.pathExtension)\n\(text)\n```\n\n\(question)" : question,
                system: "You are a coding assistant.", startsNewChat: isNew, maxTokens: 1000
            ) { piece in
                print(piece, terminator: "")
                fflush(nil)
            }
            let wait = ((reply.firstText ?? .now) - start) / .seconds(1)
            print("\n[\(String(format: "%.1f", wait)) s to the first word, "
                + "\(reply.promptTokens - reply.reusedTokens) of \(reply.promptTokens) tokens read]")
        }
    }

    /// Times the first word of each request, like code_assistant.py does.
    static func measure(_ chat: any FileChat, _ data: Data) async throws -> [Outcome] {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let requests = try decoder.decode([Request].self, from: data)
        _ = try await chat.ask(  // warm-up
            "Say hello.", system: "Be brief.", startsNewChat: true, maxTokens: 16) { _ in }
        var rows: [Outcome] = []
        for request in requests {
            let start = ContinuousClock.now
            let reply = try await chat.ask(
                request.question, system: request.system, startsNewChat: request.startsNewChat,
                maxTokens: request.maxTokens) { _ in }
            var wait, speed: Double?
            if let first = reply.firstText, let last = reply.lastText {
                wait = (first - start) / .seconds(1)
                if last > first {
                    speed = Double(reply.answerTokens - 1) / ((last - first) / .seconds(1))
                }
            }
            rows.append(Outcome(
                file: request.file, request: request.request, answer: reply.text,
                lines: request.lines, promptTokens: reply.promptTokens,
                reusedTokens: reply.reusedTokens, waitS: wait, tokS: speed))
        }
        return rows
    }

    static func file(_ path: String) -> URL {
        URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
    }
}
