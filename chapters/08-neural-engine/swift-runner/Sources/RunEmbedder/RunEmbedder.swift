// Time the exported embedder from Swift under one compute-unit preference.
//
// Swift counterpart of run_embedder.py. It reads the same .aimodel and the
// same saved inputs, and prints the timed window in the same format, so
// power_windows.py can line it up with a powermetrics log.
//
// Usage:
//   swift run -c release RunEmbedder <folder> <default|cpu|gpu|neural_engine> [seconds]

import CoreAI
import Foundation

enum RunError: Error, CustomStringConvertible {
    case usage
    case npy(String)
    case model(String)

    var description: String {
        switch self {
        case .usage:
            return "usage: RunEmbedder <folder> <default|cpu|gpu|neural_engine> [seconds]"
        case .npy(let s), .model(let s):
            return s
        }
    }
}

/// Reads a version 1 .npy file and checks its dtype string, for example "<i4".
func loadNpy(_ url: URL, descr: String) throws -> Data {
    let data = try Data(contentsOf: url)
    guard data.count > 10, data.prefix(6) == Data([0x93] + Array("NUMPY".utf8)) else {
        throw RunError.npy("\(url.lastPathComponent): not an .npy file")
    }
    let headerLen = Int(data[8]) | (Int(data[9]) << 8)
    let header = String(decoding: data[10..<(10 + headerLen)], as: UTF8.self)
    guard header.contains("'descr': '\(descr)'"), header.contains("'fortran_order': False") else {
        throw RunError.npy("\(url.lastPathComponent): expected \(descr), got \(header)")
    }
    return data.subdata(in: (10 + headerLen)..<data.count)
}

func scalars<T: BitwiseCopyable>(_ data: Data, as type: T.Type) -> [T] {
    data.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
}

func stamp() -> String {
    let f = DateFormatter()
    f.locale = Locale(identifier: "en_US_POSIX")
    f.dateFormat = "yyyy-MM-dd'T'HH:mm:ssxxx"
    return f.string(from: Date())
}

func ms(_ d: Duration) -> Double {
    Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15
}

func options(_ name: String) throws -> SpecializationOptions {
    switch name {
    case "default": return .default
    case "cpu": return SpecializationOptions(preferredComputeUnitKind: .cpu)
    case "gpu": return SpecializationOptions(preferredComputeUnitKind: .gpu)
    case "neural_engine": return SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
    default: throw RunError.usage
    }
}

func kindName(_ k: ComputeUnitKind) -> String {
    switch k {
    case .cpu: return "CPU"
    case .gpu: return "GPU"
    case .neuralEngine: return "Neural Engine"
    @unknown default: return "unknown"
    }
}

@main
struct RunEmbedder {
    static func main() async {
        do {
            try await run()
        } catch {
            print("error: \(error)")
            exit(1)
        }
    }

    static func run() async throws {
        let args = CommandLine.arguments
        guard args.count >= 3 else { throw RunError.usage }
        let folder = URL(fileURLWithPath: (args[1] as NSString).expandingTildeInPath)
        let prefer = args[2]
        let seconds = args.count > 3 ? Double(args[3]) ?? 30 : 30
        let seq = 128
        let dim = 768

        let ids = scalars(try loadNpy(folder.appending(path: "input_ids.npy"), descr: "<i4"), as: Int32.self)
        let mask = scalars(try loadNpy(folder.appending(path: "attention_mask.npy"), descr: "<f2"), as: Float16.self)
        let ref = scalars(try loadNpy(folder.appending(path: "reference_fp32.npy"), descr: "<f4"), as: Float.self)
        let n = ids.count / seq
        guard mask.count == n * seq, ref.count == n * dim else {
            throw RunError.npy("input sizes don't match: \(ids.count) ids, \(mask.count) mask, \(ref.count) reference")
        }

        func inputs(_ i: Int) -> [String: NDArray] {
            [
                "input_ids": NDArray(scalars: ids[(i * seq)..<((i + 1) * seq)], shape: [1, seq]),
                "attention_mask": NDArray(scalars: mask[(i * seq)..<((i + 1) * seq)], shape: [1, 1, 1, seq]),
            ]
        }
        let all = (0..<n).map(inputs)

        let opts = try options(prefer)
        let clock = ContinuousClock()
        let assetURL = folder.appending(path: "bge_base_fp16_s\(seq).aimodel")

        var t0 = clock.now
        let model = try await AIModel(contentsOf: assetURL, options: opts)
        let loadMs = ms(clock.now - t0)
        guard let fn = try model.loadFunction(named: "main") else {
            throw RunError.model("no function named main")
        }

        t0 = clock.now
        _ = try await fn.run(inputs: all[0])
        let firstMs = ms(clock.now - t0)

        var cosMin = 1.0
        for i in 0..<n {
            var outs = try await fn.run(inputs: all[i])
            guard let value = outs.remove("embedding"), let nd = value.ndArray else {
                throw RunError.model("no embedding output")
            }
            let emb: [Double]
            switch nd.scalarType {
            case .float16:
                emb = nd.rawView().withUnsafeBytes { p, _, _ in
                    (0..<dim).map { Double(p.assumingMemoryBound(to: Float16.self)[$0]) }
                }
            case .float32:
                emb = nd.rawView().withUnsafeBytes { p, _, _ in
                    (0..<dim).map { Double(p.assumingMemoryBound(to: Float.self)[$0]) }
                }
            default:
                throw RunError.model("unexpected output type \(nd.scalarType)")
            }
            let r = ref[(i * dim)..<((i + 1) * dim)].map(Double.init)
            let dot = zip(emb, r).reduce(0) { $0 + $1.0 * $1.1 }
            let na = emb.reduce(0) { $0 + $1 * $1 }.squareRoot()
            let nb = r.reduce(0) { $0 + $1 * $1 }.squareRoot()
            cosMin = min(cosMin, dot / (na * nb))
        }

        for i in 0..<20 {
            _ = try await fn.run(inputs: all[i % n])
        }

        var lat: [Double] = []
        print("window_start \(stamp()) prefer=swift_\(prefer)")
        let end = clock.now + .milliseconds(Int(seconds * 1000))
        var i = 0
        while clock.now < end {
            let t = clock.now
            _ = try await fn.run(inputs: all[i % n])
            lat.append(ms(clock.now - t))
            i += 1
        }
        print("window_end \(stamp()) prefer=swift_\(prefer)")

        lat.sort()
        let median = lat[lat.count / 2]
        let p90 = lat[Int(Double(lat.count) * 0.9)]
        let perS = Double(lat.count) / (lat.reduce(0, +) / 1000)
        let allowed = opts.allowedComputeUnitKinds.map(kindName).sorted().joined(separator: ", ")
        print("prefer \(prefer)")
        print("allowed \(allowed)")
        print("device_architecture \(AIModel.deviceArchitectureName)")
        print(String(format: "load_ms %.1f", loadMs))
        print(String(format: "first_call_ms %.2f", firstMs))
        print("calls \(lat.count)")
        print(String(format: "median_ms %.3f", median))
        print(String(format: "p90_ms %.3f", p90))
        print(String(format: "per_s %.1f", perS))
        print(String(format: "cosine_vs_fp32_min %.5f", cosMin))
    }
}
