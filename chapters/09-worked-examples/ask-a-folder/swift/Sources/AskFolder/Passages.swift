// Split a folder of Markdown files into passages, by the same rules as ask_folder.py.

import CryptoKit
import Foundation

struct Passage {
    /// The file and the headings above the passage.
    let place: String
    let text: String
}

enum Passages {
    static let maxWords = 180

    /// Every Markdown file in the folder and its subfolders, split into passages.
    static func read(_ folder: URL, skip: [String] = []) throws -> [Passage] {
        let found = FileManager.default.enumerator(atPath: folder.path)?.allObjects ?? []
        let names = found.compactMap { $0 as? String }
            .filter { $0.hasSuffix(".md") }
            // Leaves out hidden files and folders.
            .filter { !"\(folder.path)/\($0)".split(separator: "/").contains { $0.hasPrefix(".") } }
            .filter { name in !skip.contains { name.contains($0) } }
            .sorted { before($0, $1) }
        return try names.flatMap { name in
            let data = try Data(contentsOf: folder.appendingPathComponent(name))
            return split(String(decoding: data, as: UTF8.self), name: name)
        }
    }

    /// Splits at the headings, then into pieces of limited length.
    static func split(_ text: String, name: String) -> [Passage] {
        var passages: [Passage] = []
        var trail: [(depth: Int, title: String)] = []
        var block: [String] = []
        var inCode = false

        // Keeps table rows and code lines whole. Splits only between lines.
        func flush() {
            let place = ([name] + trail.map(\.title)).joined(separator: " > ")
            var piece: [String] = []
            var count = 0
            func close() {
                let text = piece.joined(separator: "\n")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty { passages.append(Passage(place: place, text: text)) }
            }
            for line in block {
                let words = wordCount(line)
                if !piece.isEmpty && count + words > maxWords {
                    close()
                    // A table cut in two needs its header row again.
                    let head = Array(piece.filter { $0.hasPrefix("|") }.prefix(2))
                    piece = line.hasPrefix("|") && head.count == 2 ? head : []
                    count = piece.map(wordCount).reduce(0, +)
                }
                piece.append(line)
                count += words
            }
            close()
            block = []
        }

        for part in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
            let line = String(part)
            if line.hasPrefix("```") { inCode.toggle() }
            if !inCode, let heading = heading(line) {
                flush()
                trail = trail.filter { $0.depth < heading.depth } + [heading]
            } else {
                block.append(line)
            }
        }
        flush()
        return passages
    }

    /// The same 12 characters as ask_folder.py prints, if the passages and their order match.
    static func fingerprint(_ passages: [Passage]) -> String {
        let items = passages.map {
            "{\"where\": \(quoted($0.place)), \"text\": \(quoted($0.text))}"
        }
        let json = "[" + items.joined(separator: ", ") + "]"
        let hash = SHA256.hash(data: Data(json.utf8))
        return String(hash.map { String(format: "%02x", $0) }.joined().prefix(12))
    }

    static func wordCount(_ text: String) -> Int {
        text.split(whereSeparator: \.isWhitespace).count
    }

    private static func heading(_ line: String) -> (depth: Int, title: String)? {
        let depth = line.prefix { $0 == "#" }.count
        let rest = line.dropFirst(depth)
        guard (1...6).contains(depth), rest.first == " ", rest.count > 1 else { return nil }
        return (depth, String(rest.dropFirst()))
    }

    /// Compares two paths folder by folder, the way Python sorts them.
    private static func before(_ a: String, _ b: String) -> Bool {
        let (a, b) = (a.split(separator: "/"), b.split(separator: "/"))
        for (x, y) in zip(a, b) where x != y {
            return x.utf8.lexicographicallyPrecedes(y.utf8)
        }
        return a.count < b.count
    }

    /// A JSON string written the way Python writes one, in plain ASCII.
    private static func quoted(_ text: String) -> String {
        var out = "\""
        for unit in text.utf16 {
            switch unit {
            case 0x22: out += "\\\""
            case 0x5C: out += "\\\\"
            case 0x0A: out += "\\n"
            case 0x0D: out += "\\r"
            case 0x09: out += "\\t"
            case 0x08: out += "\\b"
            case 0x0C: out += "\\f"
            case 0x20...0x7E: out.unicodeScalars.append(Unicode.Scalar(UInt8(unit)))
            default: out += String(format: "\\u%04x", Int(unit))
            }
        }
        return out + "\""
    }
}
