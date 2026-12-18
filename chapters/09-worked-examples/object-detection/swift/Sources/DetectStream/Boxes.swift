// Turn YOLOX's raw output into boxes, as find_boxes in detect_stream.py does.

import CoreML
import Foundation

struct Box {
    var x1, y1, x2, y2, score: Float
    var label: Int

    /// Intersection over union: 1 for identical boxes, 0 for boxes that don't touch.
    func overlap(_ other: Box) -> Float {
        let w = max(0, min(x2, other.x2) - max(x1, other.x1))
        let h = max(0, min(y2, other.y2) - max(y1, other.y1))
        let both = w * h
        let areas = (x2 - x1) * (y2 - y1) + (other.x2 - other.x1) * (other.y2 - other.y1)
        return both / (areas - both)
    }
}

struct BoxFinder {
    static let threshold: Float = 0.4
    static let maxOverlap: Float = 0.45

    /// Each output row belongs to one grid cell. Three grids, with steps of 8, 16 and 32 pixels.
    private let cells: [(x: Float, y: Float, step: Float)]

    init(width: Int, height: Int) {
        var all: [(x: Float, y: Float, step: Float)] = []
        for step in [8, 16, 32] {
            for y in 0..<(height / step) {
                for x in 0..<(width / step) {
                    all.append((Float(x), Float(y), Float(step)))
                }
            }
        }
        cells = all
    }

    /// A row is centre x, centre y, width, height, objectness, then one score for each class.
    func find(in output: MLMultiArray, scale: Float) throws -> [Box] {
        guard output.dataType == .float16, output.shape.count == 3,
              output.shape[1].intValue == cells.count else {
            throw RunError("unexpected output: \(output.dataType) \(output.shape)")
        }
        let columns = output.shape[2].intValue
        // Core ML may pad its rows, so step by the strides and not by the shape.
        let rowStride = output.strides[1].intValue
        let columnStride = output.strides[2].intValue

        let candidates: [Box] = output.withUnsafeBytes { raw in
            let values = raw.bindMemory(to: Float16.self)
            var found: [Box] = []
            for (row, cell) in cells.enumerated() {
                let start = row * rowStride
                func value(_ column: Int) -> Float { Float(values[start + column * columnStride]) }

                let objectness = value(4)
                guard objectness > Self.threshold else { continue }  // cheap test first
                var label = 0
                var best = value(5)
                for column in 6..<columns where value(column) > best {
                    best = value(column)
                    label = column - 5
                }
                let score = objectness * best
                guard score > Self.threshold else { continue }

                let x = (value(0) + cell.x) * cell.step
                let y = (value(1) + cell.y) * cell.step
                let halfW = exp(value(2)) * cell.step / 2
                let halfH = exp(value(3)) * cell.step / 2
                found.append(Box(x1: (x - halfW) / scale, y1: (y - halfH) / scale,
                                 x2: (x + halfW) / scale, y2: (y + halfH) / scale,
                                 score: score, label: label))
            }
            return found
        }

        // Keep the best box of each class and drop the ones that mostly cover it.
        var kept: [Box] = []
        for box in candidates.sorted(by: { $0.score > $1.score })
        where !kept.contains(where: {
            $0.label == box.label && $0.overlap(box) >= Self.maxOverlap
        }) {
            kept.append(box)
        }
        return kept
    }
}
