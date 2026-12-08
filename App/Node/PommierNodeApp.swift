// Pommier for iPadOS: the same orchard page as on the Mac, driven by the live controller.
// Models are stored in the app's Documents folder (visible in Files and the Finder).
import PommierUI
import SwiftUI
import UIKit

@main
struct PommierNodeApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            PommierRootView(store: delegate.model.store)
                .onAppear {
                    // iPadOS cuts GPU access in the background: the screen stays on while
                    // Pommier is open.
                    UIApplication.shared.isIdleTimerDisabled = true
                    delegate.model.start()
                }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { delegate.model.log.write("in the background: stages may stop until Pommier is open again") }
        }
    }
}

@MainActor
final class AppDelegate: NSObject, UIApplicationDelegate {
    let model = PommierAppModel()
}
