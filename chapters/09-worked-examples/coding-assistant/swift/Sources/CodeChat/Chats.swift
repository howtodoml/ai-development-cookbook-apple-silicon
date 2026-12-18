// Two ways to chat about a file without reading it again for every question.

import Foundation
import MLX
import MLXLMCommon

struct Reply {
    var text = ""
    var promptTokens = 0
    var reusedTokens = 0
    var answerTokens = 0
    var firstText, lastText: ContinuousClock.Instant?

    mutating func add(_ piece: String) {
        lastText = .now
        firstText = firstText ?? lastText
        text += piece
    }
}

protocol FileChat {
    /// Asks a question. A new chat starts with the system message. Both kinds reuse
    /// whatever the new prompt has in common with the last one.
    func ask(
        _ question: String, system: String, startsNewChat: Bool, maxTokens: Int,
        show: (String) -> Void
    ) async throws -> Reply
}

/// Uses PromptReader, which can go back with every kind of model.
final class SavingChat: FileChat {
    private let model: ModelContext
    private let reader: PromptReader
    private let stopTokens: Set<Int>
    private var messages: [[String: any Sendable]] = []

    init(_ model: ModelContext) {
        self.model = model
        reader = PromptReader(model.model, parameters: GenerateParameters(
            temperature: 0, prefill: PrefillParameters(stepSize: PromptReader.step)))
        stopTokens = model.configuration.eosTokenIds
            .union([model.tokenizer.eosTokenId].compactMap { $0 })
            .union(model.configuration.extraEOSTokens.compactMap(model.tokenizer.convertTokenToId))
    }

    func ask(
        _ question: String, system: String, startsNewChat: Bool, maxTokens: Int,
        show: (String) -> Void
    ) async throws -> Reply {
        if startsNewChat { messages = [["role": "system", "content": system]] }
        messages.append(["role": "user", "content": question])
        let prompt = try model.tokenizer.applyChatTemplate(
            messages: messages, tools: nil, additionalContext: ["enable_thinking": false])

        var reply = Reply()
        var (answer, reused) = try reader.read(prompt)
        reply.promptTokens = prompt.count
        reply.reusedTokens = reused
        var words = model.tokenizer.makeStreamingDetokenizer()
        while reply.answerTokens < maxTokens, let token = answer.next() {
            reader.add(token)
            reply.answerTokens += 1
            if stopTokens.contains(token) { break }
            words.append(token: token)
            if let piece = words.next() {
                reply.add(piece)
                show(piece)
            }
        }
        if let piece = words.finish() {
            reply.add(piece)
            show(piece)
        }
        messages.append(["role": "assistant", "content": reply.text])
        return reply
    }
}

/// Uses the package's own ChatSession, which is the shortest way to write this.
final class SessionChat: FileChat {
    private var session: ChatSession

    init(_ model: ModelContext) {
        session = ChatSession(
            model,
            generateParameters: GenerateParameters(
                temperature: 0, prefill: PrefillParameters(stepSize: PromptReader.step)),
            additionalContext: ["enable_thinking": false])
    }

    func ask(
        _ question: String, system: String, startsNewChat: Bool, maxTokens: Int,
        show: (String) -> Void
    ) async throws -> Reply {
        if startsNewChat {
            // Empty history, but the same cache.
            session = await session.fork(history: [])
            session.instructions = system
        }
        session.generateParameters.maxTokens = maxTokens
        var reply = Reply()
        for try await part in session.streamDetails(to: question) {
            switch part {
            case .chunk(let piece):
                reply.add(piece)
                show(piece)
            case .info(let info):
                reply.promptTokens = info.totalPromptTokenCount
                reply.reusedTokens = info.cachedPromptTokenCount
                reply.answerTokens = info.generationTokenCount
            default:
                break
            }
        }
        return reply
    }
}
