#if os(macOS)
    import AppKit
    import PommierUI
    import SwiftUI

    /// Renders the interface offscreen to PNG files, in light and dark, wide and narrow.
    /// It draws an `NSHostingView` inside a window that is never shown, so it needs no
    /// screen-recording permission.
    @MainActor
    enum SnapshotRenderer {
        enum Frame: String {
            case mac, ipad, narrow
            var width: CGFloat {
                switch self {
                case .mac: return 1280
                case .ipad: return 820  // iPad Air 11-inch, portrait
                case .narrow: return 420  // iPad split view, small Mac window
                }
            }
        }

        struct Shot {
            var scenario: MockScenario
            var frame: Frame
            var height: CGFloat
            var dark = false
            var language = "en"
            var connect = false
            var ticks = 2

            var fileName: String {
                let connectPart = connect ? "-connect" : ""
                return "\(scenario.rawValue)\(connectPart)-\(frame.rawValue)-\(dark ? "dark" : "light")-\(language).png"
            }
        }

        static var shots: [Shot] {
            func s(
                _ scenario: MockScenario, _ frame: Frame, _ height: CGFloat, dark: Bool = false, fr: Bool = false,
                connect: Bool = false
            ) -> Shot {
                Shot(
                    scenario: scenario, frame: frame, height: height, dark: dark, language: fr ? "fr" : "en",
                    connect: connect)
            }
            return [
                s(.duoRunning, .mac, 2400),
                s(.duoRunning, .mac, 2400, dark: true),
                s(.duoRunning, .mac, 2400, fr: true),
                s(.duoRunning, .ipad, 1180, connect: true),
                s(.duoRunning, .ipad, 1180, dark: true, fr: true, connect: true),
                s(.duoRunning, .narrow, 4600, dark: true),
                s(.trioKnocking, .mac, 900),
                s(.trioKnocking, .mac, 900, dark: true, fr: true),
                s(.trioKnocking, .narrow, 900),
                s(.trioRelayed, .mac, 1100),
                s(.trioRelayed, .narrow, 1300, dark: true, fr: true),
                s(.memberLeftOut, .mac, 2400),
                s(.memberLeftOut, .ipad, 3000, dark: true, fr: true),
                s(.modelTooLarge, .mac, 2600),
                s(.deviceUnreachable, .mac, 2000, dark: true),
                s(.installing, .ipad, 2600),
                s(.firstLaunch, .mac, 1500),
                s(.firstLaunch, .mac, 1500, dark: true),
                s(.firstLaunch, .narrow, 3400, fr: true),
                s(.modelTooLarge, .mac, 2600, dark: true, fr: true),
                s(.modelTooLarge, .narrow, 4000),
                s(.starting, .mac, 800),
            ]
        }

        static func renderAll(to directory: URL) {
            _ = NSApplication.shared
            NSApplication.shared.setActivationPolicy(.prohibited)
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let only = ProcessInfo.processInfo.environment["POMMIER_SNAPSHOT_FILTER"]
            for shot in shots where only.map({ shot.fileName.contains($0) }) ?? true {
                render(shot, to: directory.appendingPathComponent(shot.fileName))
            }
        }

        static func render(_ shot: Shot, to url: URL) {
            L10n.languageOverride = shot.language
            let controller = MockOrchardController(scenario: shot.scenario)
            for _ in 0..<shot.ticks { controller.tick() }
            let store = OrchardStore(controller: controller)
            RunLoop.main.run(until: Date().addingTimeInterval(0.1))

            let size = CGSize(width: shot.frame.width, height: shot.height)
            let root = PommierRootView(store: store, showsConnectionDetails: shot.connect)
                .frame(width: size.width, height: size.height)
                .environment(\.colorScheme, shot.dark ? .dark : .light)
            let host = NSHostingView(rootView: root)
            host.frame = CGRect(origin: .zero, size: size)
            let window = NSWindow(
                contentRect: host.frame, styleMask: [.borderless], backing: .buffered, defer: false)
            window.appearance = NSAppearance(named: shot.dark ? .darkAqua : .aqua)
            window.contentView = host
            host.layoutSubtreeIfNeeded()
            // Let SwiftUI settle (layout passes, timeline views) before drawing.
            RunLoop.main.run(until: Date().addingTimeInterval(0.4))
            host.layoutSubtreeIfNeeded()

            guard let rep = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { return }
            NSAppearance(named: shot.dark ? .darkAqua : .aqua)?.performAsCurrentDrawingAppearance {
                host.cacheDisplay(in: host.bounds, to: rep)
            }
            let output = trimmed(rep) ?? rep
            if let data = output.representation(using: .png, properties: [:]) {
                try? data.write(to: url)
                print("wrote \(url.lastPathComponent)")
            }
            window.contentView = nil
        }

        /// Cuts the empty band under the page: the shot heights are generous so nothing is
        /// clipped, and the blank paper below the last card is dropped, keeping a margin.
        static func trimmed(_ rep: NSBitmapImageRep) -> NSBitmapImageRep? {
            guard let data = rep.bitmapData, rep.bitsPerPixel == 32 || rep.bitsPerPixel == 24 else { return nil }
            let bpp = rep.bitsPerPixel / 8, stride = rep.bytesPerRow, w = rep.pixelsWide, h = rep.pixelsHigh
            let background = Array(UnsafeBufferPointer(start: data + (h - 1) * stride, count: bpp))
            var last = h - 1
            scan: while last > 0 {
                let row = data + last * stride
                for x in 0..<w {
                    for c in 0..<bpp where row[x * bpp + c] != background[c] { break scan }
                }
                last -= 1
            }
            let margin = rep.size.height > 0 ? Int(Double(h) / rep.size.height * 32) : 64  // 32 points
            let height = min(h, last + 1 + margin)
            guard height < h, let cg = rep.cgImage?.cropping(to: CGRect(x: 0, y: 0, width: w, height: height))
            else { return nil }
            return NSBitmapImageRep(cgImage: cg)
        }
    }
#endif
