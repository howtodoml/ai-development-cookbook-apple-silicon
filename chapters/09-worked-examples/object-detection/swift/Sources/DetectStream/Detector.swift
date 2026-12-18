// One step of the detector: shrink the frame, run the model, find the boxes.

import CoreML
import CoreVideo
import Foundation

struct StageTimes {
    var resize, model, boxes: Double
}

final class Detector {
    let width: Int
    let height: Int
    private let model: MLModel
    private let canvas: CVPixelBuffer
    private let finder: BoxFinder
    private let scale: Double
    private let covered: (width: Int, height: Int)
    private let resizer: Resizer

    init(compiled: URL, configuration: MLModelConfiguration) throws {
        model = try MLModel(contentsOf: compiled, configuration: configuration)
        guard let input = model.modelDescription.inputDescriptionsByName["image"]?.imageConstraint
        else { throw RunError("the model has no image input called image") }
        width = input.pixelsWide
        height = input.pixelsHigh
        finder = BoxFinder(width: width, height: height)
        scale = min(Double(width) / Double(frameWidth), Double(height) / Double(frameHeight))
        covered = (Int(Double(frameWidth) * scale), Int(Double(frameHeight) * scale))
        resizer = Resizer(from: (frameWidth, frameHeight), to: covered)

        // An IOSurface is memory that the CPU, GPU and Neural Engine can all read.
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary
        var buffer: CVPixelBuffer?
        let code = CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA,
                                       attributes, &buffer)
        guard code == kCVReturnSuccess, let buffer else {
            throw RunError("can't make the input image: error \(code)")
        }
        canvas = buffer
        // YOLOX expects grey where the frame doesn't reach. Each frame covers the
        // same area, so the grey is drawn once.
        CVPixelBufferLockBaseAddress(canvas, [])
        memset(CVPixelBufferGetBaseAddress(canvas)!, 114, CVPixelBufferGetBytesPerRow(canvas) * height)
        CVPixelBufferUnlockBaseAddress(canvas, [])
    }

    func step(_ frame: CVPixelBuffer) throws -> (times: StageTimes, boxes: [Box]) {
        let t0 = now()
        shrink(frame)
        let t1 = now()
        let input = try MLDictionaryFeatureProvider(
            dictionary: ["image": MLFeatureValue(pixelBuffer: canvas)])
        let result = try model.prediction(from: input)
        guard let output = result.featureValue(for: "pred")?.multiArrayValue else {
            throw RunError("the model has no output called pred")
        }
        let t2 = now()
        let boxes = try finder.find(in: output, scale: Float(scale))
        return (StageTimes(resize: t1 - t0, model: t2 - t1, boxes: now() - t2), boxes)
    }

    /// Scale the camera's buffer straight into the model's input image.
    private func shrink(_ frame: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(frame, .readOnly)
        CVPixelBufferLockBaseAddress(canvas, [])
        defer {
            CVPixelBufferUnlockBaseAddress(canvas, [])
            CVPixelBufferUnlockBaseAddress(frame, .readOnly)
        }
        let from = Picture(data: CVPixelBufferGetBaseAddress(frame)!, width: frameWidth,
                           height: frameHeight, rowBytes: CVPixelBufferGetBytesPerRow(frame))
        let to = Picture(data: CVPixelBufferGetBaseAddress(canvas)!, width: covered.width,
                         height: covered.height, rowBytes: CVPixelBufferGetBytesPerRow(canvas))
        resizer.resize(from, into: to)
    }
}

/// Counts the operations Core ML plans to run on each unit.
func planSummary(compiled: URL, configuration: MLModelConfiguration) async throws -> String {
    let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: configuration)
    guard case let .program(program) = plan.modelStructure,
          let main = program.functions["main"] else { return "not available" }
    var counts = ["CPU": 0, "GPU": 0, "Neural Engine": 0]
    for operation in main.block.operations {
        guard let usage = plan.deviceUsage(for: operation) else { continue }
        switch usage.preferred {
        case .cpu: counts["CPU", default: 0] += 1
        case .gpu: counts["GPU", default: 0] += 1
        case .neuralEngine: counts["Neural Engine", default: 0] += 1
        @unknown default: counts["other", default: 0] += 1
        }
    }
    return counts.filter { $0.value > 0 }.sorted { $0.key < $1.key }
        .map { "\($0.key) \($0.value)" }.joined(separator: ", ")
}
