// Pommier for macOS: one window, the orchard page, driven by the live controller.
//
// Launch settings (arguments such as `-POMMIER_DATA_DIR /path`, or environment variables):
// POMMIER_DATA_DIR, POMMIER_DEVICE_ID, POMMIER_DEVICE_NAME, POMMIER_API_PORT, POMMIER_LEND_GB,
// and for development POMMIER_LOCAL_MODEL_DIR, POMMIER_DEV_LAYERS, POMMIER_DEV_INTENTS,
// POMMIER_HIDDEN (no window: for several instances on one Mac).
import AppKit
import PommierOrchard
import PommierOrchardLive
import PommierUI
import SwiftUI

@main
struct PommierMacApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        Window("Pommier", id: "orchard") {
            PommierRootView(store: delegate.model.store)
                .frame(minWidth: 420, minHeight: 520)
                .onAppear { delegate.model.start() }
        }
        .defaultSize(width: 1180, height: 860)
        .commands { CommandGroup(replacing: .newItem) {} }
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let model = PommierAppModel()
    private var hidden: Bool { OrchardConfiguration.setting("POMMIER_HIDDEN") != nil }

    func applicationDidFinishLaunching(_ notification: Notification) {
        model.start()
        if hidden {
            // Development instance: no Dock icon, no window; driven through dev-intent.txt.
            NSApp.setActivationPolicy(.accessory)
            for window in NSApp.windows { window.orderOut(nil) }
            DispatchQueue.main.async {
                for window in NSApp.windows { window.orderOut(nil) }
            }
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { !hidden }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        // Unload the stage and tell the others before quitting.
        Task {
            await model.shutdown()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }
}

/// Renders the live window content offscreen to a PNG: an `NSHostingView` in a window that is
/// never shown, so no screen capture is involved.
@MainActor
enum LiveSnapshot {
    static func render(store: OrchardStore, to url: URL, dark: Bool, width: Double, log: OrchardLog) {
        let size = CGSize(width: width, height: 2400)
        let root = PommierRootView(store: store)
            .frame(width: size.width, height: size.height)
            .environment(\.colorScheme, dark ? .dark : .light)
        let host = NSHostingView(rootView: root)
        host.frame = CGRect(origin: .zero, size: size)
        let window = NSWindow(contentRect: host.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.5))
        host.layoutSubtreeIfNeeded()
        guard let rep = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { return }
        NSAppearance(named: dark ? .darkAqua : .aqua)?.performAsCurrentDrawingAppearance {
            host.cacheDisplay(in: host.bounds, to: rep)
        }
        let output = trimmed(rep) ?? rep
        if let data = output.representation(using: .png, properties: [:]) {
            try? data.write(to: url)
            log.write("DEV: wrote \(url.path)")
        }
        window.contentView = nil
    }

    /// Drops the blank band under the page, keeping a margin.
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
        let margin = rep.size.height > 0 ? Int(Double(h) / rep.size.height * 32) : 64
        let height = min(h, last + 1 + margin)
        guard height < h, let cg = rep.cgImage?.cropping(to: CGRect(x: 0, y: 0, width: w, height: height)) else { return nil }
        return NSBitmapImageRep(cgImage: cg)
    }
}
