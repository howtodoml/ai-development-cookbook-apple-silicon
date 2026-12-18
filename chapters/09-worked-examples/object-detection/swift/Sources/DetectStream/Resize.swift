// Plain bilinear resizing, the kind YOLOX was trained with.
//
// Accelerate's vImageScale gives a smoother picture, but it reads every source
// pixel. This reads four for each output pixel, and one when the sizes divide
// evenly, as 1920 to 640 does. It follows OpenCV's INTER_LINEAR.

import Foundation

/// Four bytes for each pixel, in rows that may have padding at the end.
struct Picture {
    let data: UnsafeMutableRawPointer
    let width, height, rowBytes: Int

    func row(_ y: Int) -> UnsafeMutableRawPointer { data + y * rowBytes }
}

struct Resizer {
    private static let one: Int32 = 2048  // weights are whole numbers out of 2048

    /// Two neighbouring source positions and how far the sample lies towards the second.
    private struct Sample {
        let first, second: Int
        let weight: Int32
    }

    private let columns, rows: [Sample]
    private let columnsAreWhole: Bool

    init(from: (width: Int, height: Int), to: (width: Int, height: Int)) {
        columns = Self.samples(from: from.width, to: to.width)
        rows = Self.samples(from: from.height, to: to.height)
        columnsAreWhole = columns.allSatisfy { $0.weight == 0 }
    }

    private static func samples(from: Int, to: Int) -> [Sample] {
        let ratio = Double(from) / Double(to)
        return (0..<to).map { i in
            let place = min(max((Double(i) + 0.5) * ratio - 0.5, 0), Double(from - 1))
            let first = Int(place)
            return Sample(first: first, second: min(first + 1, from - 1),
                          weight: Int32(((place - Double(first)) * Double(one)).rounded()))
        }
    }

    /// The pictures must have the sizes given to init. The output may be wider in memory.
    func resize(_ source: Picture, into output: Picture) {
        precondition(output.width == columns.count && output.height == rows.count)
        let shift = SIMD4<Int32>(repeating: 22)
        let half = SIMD4<Int32>(repeating: 1 << 21)  // rounds to the nearest value
        for (y, row) in rows.enumerated() {
            if columnsAreWhole && row.weight == 0 {
                let from = source.row(row.first).assumingMemoryBound(to: UInt32.self)
                let to = output.row(y).assumingMemoryBound(to: UInt32.self)
                for (x, column) in columns.enumerated() { to[x] = from[column.first] }
                continue
            }
            let upper = source.row(row.first).assumingMemoryBound(to: SIMD4<UInt8>.self)
            let lower = source.row(row.second).assumingMemoryBound(to: SIMD4<UInt8>.self)
            let to = output.row(y).assumingMemoryBound(to: SIMD4<UInt8>.self)
            for (x, column) in columns.enumerated() {
                let a = Self.mix(upper[column.first], upper[column.second], column.weight)
                let b = Self.mix(lower[column.first], lower[column.second], column.weight)
                // Both weights are out of 2048, so the sum is out of 2 to the power 22.
                let top: SIMD4<Int32> = a &* (Self.one - row.weight)
                let bottom: SIMD4<Int32> = b &* row.weight
                let sum: SIMD4<Int32> = top &+ bottom &+ half
                to[x] = SIMD4<UInt8>(truncatingIfNeeded: sum &>> shift)
            }
        }
    }

    @inline(__always)
    private static func mix(_ a: SIMD4<UInt8>, _ b: SIMD4<UInt8>, _ weight: Int32) -> SIMD4<Int32> {
        let first: SIMD4<Int32> = SIMD4<Int32>(truncatingIfNeeded: a) &* (one - weight)
        let second: SIMD4<Int32> = SIMD4<Int32>(truncatingIfNeeded: b) &* weight
        return first &+ second
    }
}
