// Invisible, non-activating target. The parent verifies our PID before
// setting the selection and never types into a user's foreground window.
import AppKit

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let window = NSWindow(contentRect: NSRect(x: -9500, y: -9500, width: 320, height: 140),
                      styleMask: [.titled], backing: .buffered, defer: false)
window.alphaValue = 0
window.ignoresMouseEvents = true
window.title = "VoxtLocal-test"
let input = NSTextView(frame: NSRect(x: 0, y: 0, width: 320, height: 140))
input.isEditable = true
input.string = "before|after"
input.setSelectedRange(NSRange(location: 6, length: 1))
window.contentView = input
window.makeFirstResponder(input)
window.orderBack(nil)
Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { _ in
    if input.string == "beforeLocal dictationafter" { exit(0) }
}
Timer.scheduledTimer(withTimeInterval: 6, repeats: false) { _ in exit(1) }
app.run()
