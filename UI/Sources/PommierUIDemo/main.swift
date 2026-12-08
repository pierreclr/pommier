// Demo of the Pommier interface on mock data (macOS only).
//
//   swift run PommierUIDemo [--scenario duoRunning] [--language en|fr]
//   swift run PommierUIDemo --snapshots <directory>    renders screenshots offscreen, then exits
#if os(macOS)
    import AppKit
    import PommierUI
    import SwiftUI

    struct DemoOptions {
        var scenario: MockScenario = .duoRunning
        var language: String?
        var snapshotDirectory: String?

        init(arguments: [String]) {
            var i = 1
            while i < arguments.count {
                let next = i + 1 < arguments.count ? arguments[i + 1] : nil
                switch arguments[i] {
                case "--scenario":
                    if let next, let s = MockScenario(rawValue: next) { scenario = s }
                    i += 1
                case "--language":
                    language = next
                    i += 1
                case "--snapshots":
                    snapshotDirectory = next
                    i += 1
                default: break
                }
                i += 1
            }
        }
    }

    let options = DemoOptions(arguments: CommandLine.arguments)
    L10n.languageOverride = options.language

    if let directory = options.snapshotDirectory {
        MainActor.assumeIsolated {
            SnapshotRenderer.renderAll(to: URL(fileURLWithPath: directory))
        }
        exit(0)
    } else {
        DemoApp.main()
    }

    // MARK: - Interactive demo

    struct DemoApp: App {
        @State private var controller: MockOrchardController
        @State private var store: OrchardStore

        init() {
            let controller = MockOrchardController(scenario: options.scenario)
            controller.startAnimating()
            _controller = State(initialValue: controller)
            _store = State(initialValue: OrchardStore(controller: controller))
            NSApplication.shared.setActivationPolicy(.regular)
            NSApplication.shared.activate()
        }

        var body: some Scene {
            WindowGroup("Pommier") {
                DemoRoot(controller: controller, store: store)
                    .frame(minWidth: 360, minHeight: 480)
            }
            .defaultSize(width: 1200, height: 840)
        }
    }

    struct DemoRoot: View {
        let controller: MockOrchardController
        let store: OrchardStore
        @State private var scenario: MockScenario = options.scenario

        var body: some View {
            PommierRootView(store: store)
                .toolbar {
                    ToolbarItem {
                        Picker("Scenario", selection: $scenario) {
                            ForEach(MockScenario.allCases) { Text($0.title).tag($0) }
                        }
                        .help("Mock scenario")
                    }
                }
                .onChange(of: scenario) { _, new in controller.load(new) }
        }
    }
#else
    print("PommierUIDemo runs on macOS only.")
#endif
