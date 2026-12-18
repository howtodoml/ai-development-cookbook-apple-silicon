// Run YOLOX from Swift against a camera that never waits.
//
// Swift counterpart of detect_stream.py. It loads the .mlpackage that
// detect_stream.py --convert wrote, and uses the same clock, the same buffer
// and the same check against the PyTorch original. Frames arrive as
// CVPixelBuffers, as they would from a camera in an app.
//
// Usage:
//   swift run -c release DetectStream --package <file.mlpackage> --photo <dog.jpg>
//       [--units CPU_AND_NE] [--fps 150] [--seconds 30] [--buffer 3]
//
//   --fps 0 runs flat out, with no clock, to find the top speed.
//   The reference boxes are read from the .json file beside the package.

import CoreML
import CoreVideo
import Foundation

struct RunError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

struct Options {
    var package = URL(fileURLWithPath: "/")
    var photo = URL(fileURLWithPath: "/")
    var units = "CPU_AND_NE"
    var fps = 150.0
    var seconds = 30.0
    var buffer = 3

    static let usage = """
        usage: DetectStream --package <file.mlpackage> --photo <dog.jpg>
            [--units ALL|CPU_ONLY|CPU_AND_GPU|CPU_AND_NE] [--fps 150] [--seconds 30] [--buffer 3]
        """

    init(_ arguments: [String]) throws {
        var given: [String: String] = [:]
        var rest = arguments[...]
        while let name = rest.popFirst() {
            guard name.hasPrefix("--"), let value = rest.popFirst() else {
                throw RunError(Self.usage)
            }
            given[name] = value
        }
        func number(_ name: String, _ fallback: Double) throws -> Double {
            guard let text = given.removeValue(forKey: name) else { return fallback }
            guard let value = Double(text), value.isFinite, value >= 0 else {
                throw RunError("\(name) needs a number, not \(text)")
            }
            return value
        }
        fps = try number("--fps", fps)
        seconds = try number("--seconds", seconds)
        buffer = max(1, Int(try number("--buffer", Double(buffer))))
        units = given.removeValue(forKey: "--units") ?? units
        guard let package = given.removeValue(forKey: "--package"),
              let photo = given.removeValue(forKey: "--photo"), given.isEmpty, seconds > 0 else {
            throw RunError(Self.usage)
        }
        self.package = URL(fileURLWithPath: (package as NSString).expandingTildeInPath)
        self.photo = URL(fileURLWithPath: (photo as NSString).expandingTildeInPath)
    }

    func configuration() throws -> MLModelConfiguration {
        let choices: [String: MLComputeUnits] = [
            "ALL": .all, "CPU_ONLY": .cpuOnly,
            "CPU_AND_GPU": .cpuAndGPU, "CPU_AND_NE": .cpuAndNeuralEngine,
        ]
        guard let choice = choices[units] else { throw RunError(Self.usage) }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = choice
        return configuration
    }
}

/// Seconds on a clock that only moves forward.
func now() -> Double {
    Double(DispatchTime.now().uptimeNanoseconds) / 1e9
}

/// Written straight away, so a log keeps its order.
func say(_ line: String) {
    FileHandle.standardOutput.write(Data((line + "\n").utf8))
}

func stamp() -> String {
    let f = DateFormatter()
    f.locale = Locale(identifier: "en_US_POSIX")
    f.dateFormat = "yyyy-MM-dd'T'HH:mm:ssxxx"
    return f.string(from: Date())
}

/// The value below which the given share of the list falls, between two entries if need be.
func percentile(_ values: [Double], _ share: Double) -> Double {
    let sorted = values.sorted()
    let place = share * Double(sorted.count - 1)
    let low = Int(place)
    let high = min(low + 1, sorted.count - 1)
    return sorted[low] + (sorted[high] - sorted[low]) * (place - Double(low))
}

struct StreamResult {
    var stages: [StageTimes] = []
    var delays: [Double] = []
    var offered = 0
    var dropped = 0
}

/// Feeds frames on a clock and drops the oldest when the buffer is full.
func stream(_ detector: Detector, _ frames: [CVPixelBuffer], _ options: Options) throws -> StreamResult {
    var result = StreamResult()
    let total = Int(options.fps * options.seconds)
    result.offered = total
    let start = now() + 0.1
    var i = 0
    while i < total {
        let due = start + Double(i) / options.fps
        // Sleep, never spin. A busy loop would keep a CPU core awake.
        while now() < due { Thread.sleep(forTimeInterval: max(0, due - now())) }
        let newest = min(Int((now() - start) * options.fps), total - 1)
        let oldestKept = newest - options.buffer + 1
        if i < oldestKept {
            result.dropped += oldestKept - i
            i = oldestKept
        }
        // Core ML leaves temporary objects behind. Without a pool for each
        // frame, they'd pile up until the program ends.
        let times = try autoreleasepool { try detector.step(frames[i % frames.count]).times }
        result.stages.append(times)
        result.delays.append(now() - (start + Double(i) / options.fps))
        i += 1
    }
    return result
}

func flatOut(_ detector: Detector, _ frames: [CVPixelBuffer],
             seconds: Double) throws -> (stages: [StageTimes], rate: Double) {
    var stages: [StageTimes] = []
    let start = now()
    while now() - start < seconds {
        stages.append(try autoreleasepool {
            try detector.step(frames[stages.count % frames.count]).times
        })
    }
    return (stages, Double(stages.count) / (now() - start))
}

/// Counts reference objects matched by class and by at least 0.9 overlap.
func countMatches(_ detector: Detector, _ frames: [CVPixelBuffer],
                  reference: URL) throws -> (matched: Int, of: Int, found: Int) {
    // Each row is x1, y1, x2, y2, score, class. The keys are frame numbers.
    let wanted = try JSONDecoder().decode([String: [[Float]]].self, from: Data(contentsOf: reference))
    var matched = 0, total = 0, seen = 0
    for (key, rows) in wanted {
        guard let i = Int(key), frames.indices.contains(i) else {
            throw RunError("\(reference.lastPathComponent): no frame \(key)")
        }
        let found = try detector.step(frames[i]).boxes
        seen += found.count
        total += rows.count
        for row in rows {
            guard row.count == 6 else { throw RunError("\(reference.lastPathComponent): bad row") }
            let box = Box(x1: row[0], y1: row[1], x2: row[2], y2: row[3], score: row[4], label: Int(row[5]))
            if found.contains(where: { $0.label == box.label && $0.overlap(box) >= 0.9 }) {
                matched += 1
            }
        }
    }
    return (matched, total, seen)
}

@main
struct DetectStream {
    static func main() async {
        do {
            let options = try Options(Array(CommandLine.arguments.dropFirst()))
            let compiled = try await MLModel.compileModel(at: options.package)
            defer { try? FileManager.default.removeItem(at: compiled) }
            let plan = try await planSummary(compiled: compiled, configuration: options.configuration())
            say("plan \(options.units): \(plan)")
            try run(options, compiled: compiled)
        } catch {
            say("error: \(error)")
            exit(1)
        }
    }

    // Not async, so Core ML's plain prediction call is used, one frame at a time.
    static func run(_ options: Options, compiled: URL) throws {
        let frames = try makeFrames(photo: options.photo)
        let detector = try Detector(compiled: compiled, configuration: options.configuration())
        let name = options.package.deletingPathExtension().lastPathComponent
        let reference = options.package.deletingPathExtension().appendingPathExtension("json")
        let match = try countMatches(detector, frames, reference: reference)
        for i in 0..<100 {
            _ = try autoreleasepool { try detector.step(frames[i]) }
        }

        let label = "swift_\(name)_\(options.units)_\(Int(options.fps))fps"
        var fields = [
            "\"language\": \"swift\"", "\"package\": \"\(name)\"",
            "\"size\": \"\(detector.width)x\(detector.height)\"", "\"units\": \"\(options.units)\"",
            "\"matched\": \"\(match.matched) of \(match.of)\"", "\"found\": \(match.found)",
        ]
        func ms(_ seconds: Double, _ digits: Int = 2) -> String {
            String(format: "%.\(digits)f", seconds * 1000)
        }
        let stages: [StageTimes]
        say("window_start \(stamp()) prefer=\(label)")
        if options.fps > 0 {
            let result = try stream(detector, frames, options)
            say("window_end \(stamp()) prefer=\(label)")
            stages = result.stages
            let share = 100 * Double(result.dropped) / Double(max(result.offered, 1))
            fields += [
                "\"fps\": \(options.fps)", "\"buffer\": \(options.buffer)",
                "\"offered\": \(result.offered)", "\"dropped\": \(result.dropped)",
                "\"dropped_pct\": " + String(format: "%.2f", share),
                "\"delay_ms\": {\"median\": \(ms(percentile(result.delays, 0.5))), "
                    + "\"p99\": \(ms(percentile(result.delays, 0.99))), "
                    + "\"max\": \(ms(result.delays.max() ?? 0))}",
            ]
        } else {
            let result = try flatOut(detector, frames, seconds: options.seconds)
            say("window_end \(stamp()) prefer=\(label)")
            stages = result.stages
            fields.append("\"top_fps\": " + String(format: "%.1f", result.rate))
        }
        func median(_ stage: KeyPath<StageTimes, Double>) -> String {
            ms(percentile(stages.map { $0[keyPath: stage] }, 0.5), 3)
        }
        fields.append("\"stage_ms\": {\"resize\": \(median(\.resize)), "
            + "\"model\": \(median(\.model)), \"boxes\": \(median(\.boxes))}")
        say("{" + fields.joined(separator: ", ") + "}")
    }
}
