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
/// Like a browser page: answer success to an Accessibility write and ignore it.
final class DeafTextView: NSTextView {
    override func setAccessibilitySelectedText(_ accessibilitySelectedText: String?) {}
    override func accessibilitySetValue(_ value: Any?, forAttribute attribute: NSAccessibility.Attribute) {
        if attribute != .selectedText { super.accessibilitySetValue(value, forAttribute: attribute) }
    }
}

func textView(_ type: NSTextView.Type, _ name: String, _ text: String, y: CGFloat) -> NSTextView {
    let view = type.init(frame: NSRect(x: 0, y: y, width: 320, height: 40))
    view.isEditable = true
    view.string = text
    view.setAccessibilityIdentifier(name)
    return view
}
let input = textView(NSTextView.self, "main", "beforeafter", y: 100)
input.setSelectedRange(NSRange(location: 6, length: 0))
let plain = textView(NSTextView.self, "plain", "", y: 50)
let deaf = textView(DeafTextView.self, "deaf", "quiet", y: 0)
let content = NSView(frame: NSRect(x: 0, y: 0, width: 320, height: 140))
for view in [input, plain, deaf] { content.addSubview(view) }
window.contentView = content
window.makeFirstResponder(input)
window.orderBack(nil)
var complete = false
var revised = false
Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { _ in
    if deaf.string != "quiet" { exit(2) }
    if input.string == "beforeLocal dictationafter" && plain.string == "Write" { complete = true }
    if complete && input.string == "beforeLocal dictation, revised.after" { revised = true }
    if revised && input.string == "beforeafter" && input.selectedRange() == NSRange(location: 6, length: 0) {
        exit(0)
    }
}
Timer.scheduledTimer(withTimeInterval: 6, repeats: false) { _ in exit(1) }
app.run()
