// The pretend camera: Full HD views that pan across one enlarged photo.

import CoreGraphics
import CoreVideo
import Foundation
import ImageIO

let frameWidth = 1920
let frameHeight = 1080

/// Returns 600 pixel buffers in BGRA, like the ones a camera hands to an app.
/// They're views into one large picture, so no frame is copied. That picture is
/// never freed, because the frames are in use until the program ends.
func makeFrames(photo: URL, count: Int = 600) throws -> [CVPixelBuffer] {
    guard let source = CGImageSourceCreateWithURL(photo as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        throw RunError("can't read \(photo.path)")
    }
    let scale = max(Double(frameWidth) * 1.25 / Double(image.width),
                    Double(frameHeight) * 1.25 / Double(image.height))
    let small = try decode(image)
    defer { small.data.deallocate() }
    let big = allocate(width: Int((Double(image.width) * scale).rounded()),
                       height: Int((Double(image.height) * scale).rounded()))
    Resizer(from: (small.width, small.height), to: (big.width, big.height)).resize(small, into: big)

    let maxX = Double(big.width - frameWidth)
    let maxY = Double(big.height - frameHeight)
    return try (0..<count).map { i in
        let t = 0.5 - 0.5 * cos(2 * Double.pi * Double(i) / Double(count))
        let corner = big.row(Int(t * maxY)) + Int(t * maxX) * 4
        var frame: CVPixelBuffer?
        let code = CVPixelBufferCreateWithBytes(
            nil, frameWidth, frameHeight, kCVPixelFormatType_32BGRA,
            corner, big.rowBytes, nil, nil, nil, &frame)
        guard code == kCVReturnSuccess, let frame else {
            throw RunError("can't make a frame: error \(code)")
        }
        return frame
    }
}

private func allocate(width: Int, height: Int) -> Picture {
    let rowBytes = width * 4
    let data = UnsafeMutableRawPointer.allocate(byteCount: rowBytes * height, alignment: 64)
    data.initializeMemory(as: UInt8.self, repeating: 255, count: rowBytes * height)
    return Picture(data: data, width: width, height: height, rowBytes: rowBytes)
}

private func decode(_ image: CGImage) throws -> Picture {
    let buffer = allocate(width: image.width, height: image.height)
    // Draw in the photo's own colour space, so the values aren't converted.
    let layout = CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
    guard let space = image.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(data: buffer.data, width: image.width, height: image.height,
                                  bitsPerComponent: 8, bytesPerRow: buffer.rowBytes,
                                  space: space, bitmapInfo: layout) else {
        buffer.data.deallocate()
        throw RunError("can't decode the photo")
    }
    context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
    return buffer
}
