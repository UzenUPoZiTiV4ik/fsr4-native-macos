// Draws docs/images/optimization.png: the height of every number is its GPU time.
// Run from the repository root: swift docs/posters/optimization/poster.swift
import AppKit

struct Benchmark: Decodable {
    struct Model: Decodable { let median_round_mean_ms: Double }
    let models: [String: Model]
}

struct Milestone {
    let milliseconds: Double
    let title: String
    let detail: String
    var label: String { String(format: "%.1f", milliseconds) }
}

let benchmarkFile = URL(fileURLWithPath: "docs/benchmarks/fsr402-fp16-vs-v5.3-m5.json")
let benchmark = try JSONDecoder().decode(Benchmark.self, from: Data(contentsOf: benchmarkFile))

func milestone(_ model: String, title: String, detail: String) -> Milestone {
    Milestone(milliseconds: benchmark.models[model]!.median_round_mean_ms, title: title, detail: detail)
}

let milestones = [
    milestone("FSR 4.0.2 FP16", title: "FSR 4.0.2", detail: "FP16 shaders"),
    milestone("FSR 4.0.2 INT8", title: "FSR 4.0.2", detail: "Native INT8"),
    milestone("Full", title: "Full", detail: "FSR 4.1.1"),
    milestone("Lite RG", title: "Lite", detail: "with Reduced Grid"),
]

let canvas = CGSize(width: 2400, height: 1260)
let margin: CGFloat = 120
let baseline: CGFloat = 320
let columnGap: CGFloat = 84
let smallestColumn: CGFloat = 300

let vermilion = CGColor(srgbRed: 0.945, green: 0.271, blue: 0.106, alpha: 1)
let ink = CGColor(srgbRed: 0.075, green: 0.047, blue: 0.039, alpha: 1)
let white = CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1)

let context = CGContext(data: nil, width: Int(canvas.width), height: Int(canvas.height), bitsPerComponent: 8,
                        bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!

func textLine(_ text: String, font name: String, size: CGFloat, color: CGColor, tracking: CGFloat = 0) -> CTLine {
    let font = CTFontCreateWithName(name as CFString, size, nil)
    precondition(CTFontCopyPostScriptName(font) as String == name, "Missing font \(name)")
    let attributes: [CFString: Any] = [kCTFontAttributeName: font, kCTForegroundColorAttributeName: color,
                                       kCTKernAttributeName: tracking]
    return CTLineCreateWithAttributedString(CFAttributedStringCreate(nil, text as CFString, attributes as CFDictionary)!)
}

func inkBounds(_ line: CTLine) -> CGRect {
    CTLineGetBoundsWithOptions(line, .useGlyphPathBounds)
}

/// Places the visible edge of the text, not its side bearing, on x.
func draw(_ line: CTLine, x: CGFloat, y: CGFloat) {
    context.textPosition = CGPoint(x: x - inkBounds(line).minX, y: y)
    CTLineDraw(line, context)
}

let numberFont = "HelveticaNeue-CondensedBold"
let textFont = "HelveticaNeue-Medium"
let boldFont = "HelveticaNeue-Bold"

/// Height of a flat digit for a one-point font, so that digit height equals GPU time exactly.
let digitHeight = inkBounds(textLine("7", font: numberFont, size: 1000, color: ink)).height / 1000

func numberLine(_ milestone: Milestone, pixelsPerMillisecond: CGFloat, color: CGColor) -> CTLine {
    let size = milestone.milliseconds * pixelsPerMillisecond / digitHeight
    return textLine(milestone.label, font: numberFont, size: size, color: color, tracking: -size * 0.012)
}

func columnWidths(_ pixelsPerMillisecond: CGFloat) -> [CGFloat] {
    milestones.map { max(smallestColumn, inkBounds(numberLine($0, pixelsPerMillisecond: pixelsPerMillisecond, color: ink)).width) }
}

// The largest scale at which all columns fill the width.
var pixelsPerMillisecond: CGFloat = 10
let available = canvas.width - 2 * margin - columnGap * CGFloat(milestones.count - 1)
while columnWidths(pixelsPerMillisecond + 0.1).reduce(0, +) <= available { pixelsPerMillisecond += 0.1 }

context.setFillColor(vermilion)
context.fill(CGRect(origin: .zero, size: canvas))

let first = milestones.first!, last = milestones.last!
let speedup = String(format: "%.0f", first.milliseconds / last.milliseconds)
for (index, sentence) in ["FSR 4 upscaling on a Mac", "now runs \(speedup)× faster."].enumerated() {
    draw(textLine(sentence, font: boldFont, size: 92, color: ink, tracking: -2.6),
         x: margin, y: canvas.height - margin - 68 - CGFloat(index) * 104)
}

var x = margin
for (milestone, width) in zip(milestones, columnWidths(pixelsPerMillisecond)) {
    let color = milestone.milliseconds == last.milliseconds ? white : ink
    draw(numberLine(milestone, pixelsPerMillisecond: pixelsPerMillisecond, color: color), x: x, y: baseline)
    draw(textLine(milestone.title, font: boldFont, size: 34, color: color, tracking: -0.4), x: x, y: baseline - 74)
    draw(textLine(milestone.detail, font: textFont, size: 34, color: color, tracking: -0.4), x: x, y: baseline - 118)
    x += width + columnGap
}

draw(textLine("Digit height is GPU time per frame in milliseconds. Apple M5, 720p to 1080p. Lite is a smaller AMD model. Upscaling only, not game FPS.",
              font: textFont, size: 28, color: ink), x: margin, y: margin - 28)

let image = NSBitmapImageRep(cgImage: context.makeImage()!)
let output = URL(fileURLWithPath: "docs/images/optimization.png")
try image.representation(using: .png, properties: [:])!.write(to: output)
print("\(output.path): \(pixelsPerMillisecond) px per ms, \(speedup)x")
