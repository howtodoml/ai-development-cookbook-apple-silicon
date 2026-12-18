// The record the model fills in, and the checks that decide whether to trust it.
// The same rules as extract_records.py with --ask copy.

import Foundation

/// A value from the model's JSON. It may not be the type that was asked for.
enum Field: Codable, Equatable {
    case missing
    case flag(Bool)
    case whole(Int)
    case number(Double)
    case text(String)

    init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer()
        if value.decodeNil() { self = .missing
        } else if let v = try? value.decode(Bool.self) { self = .flag(v)
        } else if let v = try? value.decode(Int.self) { self = .whole(v)
        } else if let v = try? value.decode(Double.self) { self = .number(v)
        } else if let v = try? value.decode(String.self) { self = .text(v)
        } else { self = .text("(not a single value)") }  // a list or an object
    }

    func encode(to encoder: Encoder) throws {
        var value = encoder.singleValueContainer()
        switch self {
        case .missing: try value.encodeNil()
        case .flag(let v): try value.encode(v)
        case .whole(let v): try value.encode(v)
        case .number(let v): try value.encode(v)
        case .text(let v): try value.encode(v)
        }
    }

    var amount: Double? {
        switch self {
        case .whole(let v): Double(v)
        case .number(let v): v
        default: nil
        }
    }

    /// The value as words, or nil if there's nothing in it.
    var words: String? {
        switch self {
        case .whole(let v): v == 0 ? nil : String(v)
        case .number(let v): v == 0 ? nil : String(v)
        case .text(let v): v.isEmpty ? nil : v
        case .missing, .flag: nil
        }
    }
}

/// A calendar day with no time and no time zone.
struct Day: Hashable, Comparable, CustomStringConvertible {
    let year, month, day: Int

    init?(year: Int, month: Int, day: Int) {
        let parts = DateComponents(calendar: Calendar(identifier: .gregorian),
                                   year: year, month: month, day: day)
        guard parts.isValidDate else { return nil }
        (self.year, self.month, self.day) = (year, month, day)
    }

    static func < (a: Day, b: Day) -> Bool {
        (a.year, a.month, a.day) < (b.year, b.month, b.day)
    }

    var description: String { String(format: "%04d-%02d-%02d", year, month, day) }
}

struct Record {
    static let keys: Set<String> = [
        "supplier", "invoice_number", "po_number", "invoice_date", "terms",
        "currency", "subtotal", "tax", "total",
    ]
    static let amounts = ["subtotal", "tax", "total"]

    /// What the model copied out of the message.
    let fields: [String: Field]
    /// What code worked out from the copied words.
    let invoiceDate, dueDate: Day?
    let paymentDays: Int?

    /// Reads the JSON object in the answer. Returns nil if there isn't a usable one.
    init?(answer: String) {
        guard let start = answer.firstIndex(of: "{"), let end = answer.lastIndex(of: "}"),
              start < end,
              let fields = try? JSONDecoder().decode(
                [String: Field].self, from: Data(answer[start...end].utf8)),
              Set(fields.keys) == Self.keys else { return nil }
        self.fields = fields
        let terms = fields["terms"]?.words ?? ""
        invoiceDate = Text.dates(in: fields["invoice_date"]?.words ?? "").first ?? nil
        dueDate = Text.dates(in: terms).first ?? nil
        let days = Text.groups(#"(\d+) days"#, in: terms).first?[1].flatMap { Int($0) }
        paymentDays = dueDate == nil ? days : nil
    }

    /// Checks a record using only the message it came from.
    static func problems(_ record: Record?, message: String) -> [String] {
        guard let record else { return ["no usable JSON"] }
        var found: [String] = []
        func appears(_ key: String) -> Bool {
            guard let words = record.fields[key]?.words else { return false }
            return Text.appears(words, in: message)
        }

        let amounts = Self.amounts.compactMap { record.fields[$0]?.amount }
        if amounts.count < 3 {
            found.append("an amount isn't a number")
        } else {
            if abs(amounts[0] + amounts[1] - amounts[2]) >= 0.005 {
                found.append("the sums don't add up")
            }
            // Compare digits only, so 1,234.50 and 1.234,50 are the same amount.
            let written = Set(Text.groups(#"\d[\d.,]*"#, in: message).map { match in
                String((match[0] ?? "").filter(\.isNumber).drop { $0 == "0" })
            })
            for (key, amount) in zip(Self.amounts, amounts)
            where !written.contains(String(format: "%.0f", amount * 100)) {
                found.append("\(key) isn't in the message")
            }
        }
        for key in ["supplier", "invoice_number", "currency"] where !appears(key) {
            found.append("\(key) isn't in the message")
        }
        // An order number is allowed to be missing.
        if record.fields["po_number"]?.words != nil && !appears("po_number") {
            found.append("po_number isn't in the message")
        }
        for key in ["invoice_date", "terms"] where !appears(key) {
            found.append("\(key) isn't in the message")
        }
        if (record.dueDate == nil) == (record.paymentDays == nil) {
            found.append("needs a due date or a payment term, not both or neither")
        }
        if let days = record.paymentDays, !Text.appears("\(days) days", in: message) {
            found.append("payment_days isn't in the message")
        }
        guard let issued = record.invoiceDate else { return found + ["a date can't be read"] }
        if let due = record.dueDate, due <= issued {
            found.append("due date isn't after the invoice date")
        }
        let inMessage = Set(Text.dates(in: message).compactMap { $0 })
        if !Set([issued, record.dueDate].compactMap { $0 }).isSubset(of: inMessage) {
            found.append("a date isn't in the message")
        }
        return found
    }
}

enum Text {
    private static let months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    /// 2026-03-14, 14 March 2026, 14 Mar 26 or Mar 14, 2026.
    private static let writtenDate =
        #"(\d{4})-(\d\d)-(\d\d)"#
        + #"|(\d{1,2}) ([A-Z][a-z]{2})[a-z]* (\d{4}|\d\d)"#
        + #"|([A-Z][a-z]{2})[a-z]* (\d{1,2}), (\d{4})"#

    /// Every match, as the whole match followed by its groups.
    static func groups(_ pattern: String, in text: String, ignoreCase: Bool = false) -> [[String?]] {
        guard let regex = try? NSRegularExpression(
            pattern: pattern, options: ignoreCase ? [.caseInsensitive] : []) else { return [] }
        return regex.matches(in: text, range: NSRange(text.startIndex..., in: text)).map { match in
            (0..<match.numberOfRanges).map { i in
                Range(match.range(at: i), in: text).map { String(text[$0]) }
            }
        }
    }

    /// The dates written in the text. One that doesn't exist, like 31 June, is nil.
    static func dates(in text: String) -> [Day?] {
        groups(writtenDate, in: text).map { g in
            func number(_ i: Int) -> Int? { g[i].flatMap { Int($0) } }
            func month(_ i: Int) -> Int? {
                g[i].flatMap { months.firstIndex(of: $0) }.map { $0 + 1 }
            }
            let parts: (Int?, Int?, Int?)
            if g[1] != nil {
                parts = (number(1), number(2), number(3))
            } else if g[4] != nil {
                let year = number(6).map { g[6]?.count == 2 ? 2000 + $0 : $0 }
                parts = (year, month(5), number(4))
            } else {
                parts = (number(9), month(7), number(8))
            }
            guard let y = parts.0, let m = parts.1, let d = parts.2 else { return nil }
            return Day(year: y, month: m, day: d)
        }
    }

    /// True if the value is in the message as a whole, not as part of a longer one.
    static func appears(_ value: String, in message: String) -> Bool {
        func tidy(_ text: String) -> String {
            text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        }
        let words = NSRegularExpression.escapedPattern(for: tidy(value))
        return !groups(#"(?<![\w/-])"# + words + #"(?![\w/-])"#,
                       in: tidy(message), ignoreCase: true).isEmpty
    }
}
