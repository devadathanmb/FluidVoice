#if DEBUG
import AppKit

/// Explicit launch-only diagnostics. Release builds have no observer or simulated installer.
@MainActor
enum UpdatePromptSimulation {
    static let isEnabled = ProcessInfo.processInfo.environment["FLUIDVOICE_UPDATE_UI_SIMULATION"] == "1"
}
#endif
