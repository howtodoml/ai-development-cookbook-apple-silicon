// Turn messages into checked records from Swift, one at a time.
//
// Swift counterpart of extract_records.py with --ask copy. The model finds and
// copies, and plain code works out the dates and decides which records to trust.
//
// Usage:
//   ExtractRecords --messages <messages.json> [--model mlx-community/Qwen3-4B-4bit]
//       [--max-tokens 300] [--out answers.json]
//
//   The messages are a JSON list of strings. extract_records.py --write makes one,
//   and its --score option scores the file that --out writes.
//
// Written against mlx-swift-lm 3.33.0. Build it with xcodebuild, because
// swift build can't compile MLX's Metal code.

import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

let instructions = """
    Read the message and fill in one JSON object with exactly these keys:
    supplier: the company that sent the invoice
    invoice_number: the number of the invoice being sent now
    po_number: the purchase order number, or null if there isn't one
    invoice_date: the date of the invoice, copied exactly as it is written
    terms: the words that say when payment is due, copied exactly as they are written
    currency: the three-letter currency code
    subtotal: the amount before tax, as a number
    tax: the tax amount, as a number
    total: the amount of this invoice including tax, as a number
    Reply with the JSON object only.

    Message:

    """

struct RunError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

/// One line of the output file.
struct Outcome: Encodable {
    let text, answer: String
    let flags: [String]
    let fields: [String: Field]?
    let invoiceDate, dueDate: String?
    let paymentDays: Int?
}

struct OutputFile: Encodable {
    let model: String
    let seconds, peakGb: Double
    let medianPromptTokens, answerTokens: Int
    let records: [Outcome]
}

struct Reply {
    var text = ""
    var promptTokens = 0
    var answerTokens = 0
}

/// Sends one prompt to the model. Temperature 0 always takes the likeliest token.
func ask(_ model: ModelContainer, _ prompt: String, maxTokens: Int) async throws -> Reply {
    let input = try await model.prepare(
        input: UserInput(prompt: prompt, additionalContext: ["enable_thinking": false]))
    var reply = Reply()
    let parts = try await model.generate(
        input: input, parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0))
    for await part in parts {
        switch part {
        case .chunk(let text):
            reply.text += text
        case .info(let info):
            reply.promptTokens = info.promptTokenCount
            reply.answerTokens = info.generationTokenCount
        default:
            break
        }
    }
    return reply
}

@main
struct ExtractRecords {
    static let usage = """
        usage: ExtractRecords --messages <messages.json> [--model mlx-community/Qwen3-4B-4bit]
            [--max-tokens 300] [--out answers.json]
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
        var given = ["--model": "mlx-community/Qwen3-4B-4bit", "--max-tokens": "300"]
        var rest = arguments[...]
        while let name = rest.popFirst() {
            guard ["--messages", "--model", "--max-tokens", "--out"].contains(name),
                  let value = rest.popFirst() else { throw RunError(usage) }
            given[name] = value
        }
        guard let path = given["--messages"], let name = given["--model"],
              let maxTokens = given["--max-tokens"].flatMap({ Int($0) }) else {
            throw RunError(usage)
        }
        let messages = try JSONDecoder().decode([String].self, from: Data(contentsOf: file(path)))
        guard let first = messages.first else { throw RunError("no messages in \(path)") }

        // Uses the same download folder as the Python tools.
        let model = try await #huggingFaceLoadModelContainer(
            configuration: ModelConfiguration(id: name))
        _ = try await ask(model, instructions + first, maxTokens: maxTokens)  // warm-up

        Memory.peakMemory = 0
        let clock = ContinuousClock()
        let start = clock.now
        var outcomes: [Outcome] = []
        var promptTokens: [Int] = []
        var answerTokens = 0
        for (i, message) in messages.enumerated() {
            let reply = try await ask(model, instructions + message, maxTokens: maxTokens)
            let record = Record(answer: reply.text)
            let flags = Record.problems(record, message: message)
            if !flags.isEmpty {
                print("message \(i + 1) needs a person: \(flags.joined(separator: ", "))")
            }
            outcomes.append(Outcome(
                text: message, answer: reply.text, flags: flags, fields: record?.fields,
                invoiceDate: record?.invoiceDate?.description,
                dueDate: record?.dueDate?.description, paymentDays: record?.paymentDays))
            promptTokens.append(reply.promptTokens)
            answerTokens += reply.answerTokens
        }
        let seconds = (clock.now - start) / .seconds(1)

        let held = outcomes.filter { !$0.flags.isEmpty }.count
        print("\(messages.count) messages in \(String(format: "%.1f", seconds)) s, "
            + "\(Int(3600 * Double(messages.count) / seconds)) an hour. "
            + "\(messages.count - held) records passed, \(held) need a person.")
        if let out = given["--out"] {
            let result = OutputFile(
                model: name, seconds: seconds, peakGb: Double(Memory.peakMemory) / 1e9,
                medianPromptTokens: promptTokens.sorted()[promptTokens.count / 2],
                answerTokens: answerTokens, records: outcomes)
            let encoder = JSONEncoder()
            encoder.keyEncodingStrategy = .convertToSnakeCase
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(result).write(to: file(out))
        }
    }

    static func file(_ path: String) -> URL {
        URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
    }
}
