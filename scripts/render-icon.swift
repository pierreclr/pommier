// Renders Design/pommier-icon.svg into the app icon sets of App/Mac and App/Node.
// Usage (from the repository root): swift scripts/render-icon.swift
import AppKit

let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
let svg = root.appendingPathComponent("Design/pommier-icon.svg")
guard let image = NSImage(contentsOf: svg) else { fatalError("cannot read \(svg.path)") }
// The iPad icon is full bleed: the same drawing without the rounded square's outline.
let svgText = try! String(contentsOf: svg, encoding: .utf8)
    .replacingOccurrences(of: ##"stroke="#d4d4d4" stroke-width="3""##, with: "")
guard let fullBleed = NSImage(data: Data(svgText.utf8)) else { fatalError("cannot read the full-bleed variant") }

/// Draws `source` (in the SVG's 1024-point space) into a square bitmap of `pixels`.
func render(_ image: NSImage = image, pixels: Int, source: CGRect, background: NSColor?) -> Data {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels, bitsPerSample: 8,
        samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    rep.size = NSSize(width: pixels, height: pixels)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    NSGraphicsContext.current?.imageInterpolation = .high
    let target = NSRect(x: 0, y: 0, width: pixels, height: pixels)
    if let background {
        background.setFill()
        target.fill()
    }
    image.draw(in: target, from: source, operation: .sourceOver, fraction: 1)
    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

func write(_ data: Data, _ path: String) {
    let url = root.appendingPathComponent(path)
    try! FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try! data.write(to: url)
}

let full = CGRect(x: 0, y: 0, width: 1024, height: 1024)
// macOS: the SVG already has the system's margins and rounded square.
let macSet = "App/Mac/Assets.xcassets/AppIcon.appiconset"
var macImages: [[String: String]] = []
for points in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let name = "icon_\(points)x\(points)\(scale == 2 ? "@2x" : "").png"
        write(render(pixels: points * scale, source: full, background: nil), "\(macSet)/\(name)")
        macImages.append(["idiom": "mac", "size": "\(points)x\(points)", "scale": "\(scale)x", "filename": name])
    }
}
// iPadOS: full bleed and opaque; the system rounds the corners.
let iosSet = "App/Node/Assets.xcassets/AppIcon.appiconset"
let inner = CGRect(x: 100, y: 100, width: 824, height: 824)
write(render(fullBleed, pixels: 1024, source: inner, background: .white), "\(iosSet)/icon-1024.png")
let iosImages = [["idiom": "universal", "platform": "ios", "size": "1024x1024", "filename": "icon-1024.png"]]

func contents(_ images: [[String: String]]) -> Data {
    try! JSONSerialization.data(
        withJSONObject: ["images": images, "info": ["author": "xcode", "version": 1]],
        options: [.prettyPrinted, .sortedKeys])
}
write(contents(macImages), "\(macSet)/Contents.json")
write(contents(iosImages), "\(iosSet)/Contents.json")
for set in ["App/Mac/Assets.xcassets", "App/Node/Assets.xcassets"] {
    write(try! JSONSerialization.data(withJSONObject: ["info": ["author": "xcode", "version": 1]]), "\(set)/Contents.json")
}
print("icons written")
