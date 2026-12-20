// SPDX-License-Identifier: MIT
import Foundation

/// Inspect the actual Mach-O slices without depending on lipo or Xcode at install time.
struct D3DMetal {
    static let hook = Data("@loader_path/libfsr4hook.dylib".utf8)
    struct Slice {
        let architecture: String
        let range: Range<Int>
        let uuid: Data?
        let commands: Int
        let end: Int
        let firstContent: Int
        let patched: Bool
    }

    let bytes: Data
    let slices: [Slice]
    var architectures: String { slices.map(\.architecture).joined(separator: " + ") }
    var patched: Bool { slices.contains(where: \.patched) }

    init(_ url: URL) throws {
        try self.init(bytes: Data(contentsOf: url, options: .mappedIfSafe))
    }

    init(bytes: Data) throws {
        let invalid = InstallFailure("Invalid or truncated D3DMetal Mach-O. No changes made.")
        func word(_ offset: Int) throws -> Int {
            guard offset >= 0, offset <= bytes.count - 4 else { throw invalid }
            return bytes.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: offset, as: UInt32.self)) }
        }

        // Universal headers are big endian. Section offsets inside each
        // little-endian Mach-O remain relative to its own slice.
        let magic = try word(0)
        var ranges: [(Range<Int>, Int)] = []
        if magic == 0xbebafeca || magic == 0xbfbafeca {
            func big(_ offset: Int) throws -> Int { Int(UInt32(try word(offset)).bigEndian) }
            let count = try big(4)
            let wide = magic == 0xbfbafeca
            let stride = wide ? 32 : 20
            guard (1...2).contains(count) else { throw invalid }
            let tableEnd = 8 + count * stride
            for index in 0..<count {
                let entry = 8 + stride * index
                // The installer only supports slices smaller than 4 GiB.
                if wide {
                    guard try big(entry + 8) == 0, try big(entry + 16) == 0 else { throw invalid }
                }
                let offset = try big(entry + (wide ? 12 : 8))
                let size = try big(entry + (wide ? 20 : 12))
                let alignment = try big(entry + (wide ? 24 : 16))
                let range = offset..<(offset + size)
                guard offset >= tableEnd, range.upperBound <= bytes.count, alignment < 32,
                      offset.isMultiple(of: 1 << alignment),
                      !ranges.contains(where: { $0.0.overlaps(range) }) else { throw invalid }
                ranges.append((range, try big(entry)))
            }
        } else {
            ranges.append((0..<bytes.count, try word(4)))
        }

        var parsed: [Slice] = []
        for (range, cpu) in ranges {
            let start = range.lowerBound
            guard range.count >= 32, try word(start) == 0xfeedfacf,
                  try word(start + 4) == cpu, try word(start + 12) == 6 else { throw invalid }
            let arch: String
            switch cpu {
            case 0x01000007: arch = "x86_64"
            case 0x0100000c: arch = "arm64"
            default: throw InstallFailure("Unsupported D3DMetal CPU type \(cpu). Expected arm64 or x86_64.")
            }
            guard !parsed.contains(where: { $0.architecture == arch }) else { throw invalid }
            let count = try word(start + 16)
            let end = start + 32 + (try word(start + 20))
            guard end <= range.upperBound else { throw invalid }
            var cursor = start + 32
            var firstContent = range.upperBound
            var uuid: Data?
            var hasText = false
            for _ in 0..<count {
                guard cursor + 8 <= end else { throw invalid }
                let command = try word(cursor)
                let length = try word(cursor + 4)
                guard length >= 8, length % 8 == 0, cursor + length <= end else { throw invalid }
                if command == 0x1b { // LC_UUID survives ad hoc signing
                    guard length == 24, uuid == nil else { throw invalid }
                    uuid = bytes.subdata(in: cursor + 8..<cursor + 24)
                }
                if command == 0x19 { // LC_SEGMENT_64
                    guard length >= 72 else { throw invalid }
                    let sections = try word(cursor + 64)
                    guard 72 + 80 * sections <= length else { throw invalid }
                    for index in 0..<sections {
                        let section = cursor + 72 + index * 80
                        let offset = try word(section + 48)
                        if offset > 0 { firstContent = min(firstContent, start + offset) }
                        if bytes[section..<(section + 7)].elementsEqual("__text\0".utf8) {
                            guard offset > 0, offset < range.count else { throw invalid }
                            hasText = true
                        }
                    }
                }
                cursor += length
            }
            guard cursor == end, hasText, firstContent >= end else { throw invalid }
            let patched = bytes.range(of: Self.hook, in: start + 32..<end) != nil
            parsed.append(Slice(architecture: arch, range: range, uuid: uuid, commands: count,
                                end: end, firstContent: firstContent, patched: patched))
        }
        self.bytes = bytes
        slices = parsed
    }

    func verifyBackup(_ original: D3DMetal) throws {
        guard !original.patched, slices.count == original.slices.count,
              slices.allSatisfy({ current in
                  current.patched && current.uuid != nil && original.slices.contains {
                      $0.architecture == current.architecture && $0.uuid == current.uuid
                  }
              }) else {
            throw InstallFailure("D3DMetal backup does not match this CrossOver build. No changes made.")
        }
    }

    func addingHook() throws -> Data {
        guard !patched else { throw InstallFailure("D3DMetal already contains the FSR4 hook.") }
        let length = (24 + Self.hook.count + 8) & ~7
        var output = bytes
        func put(_ offset: Int, _ value: Int) {
            withUnsafeBytes(of: UInt32(value).littleEndian) {
                output.replaceSubrange(offset..<(offset + 4), with: $0)
            }
        }
        for slice in slices {
            let start = slice.range.lowerBound
            let end = slice.end
            guard end + length <= slice.firstContent,
                  bytes[end..<(end + length)].allSatisfy({ $0 == 0 }) else {
                throw InstallFailure("Insufficient D3DMetal header space for \(slice.architecture). No changes made.")
            }
            put(start + 16, slice.commands + 1)
            put(start + 20, end - start - 32 + length)
            // LC_LOAD_DYLIB, name offset, timestamp and versions.
            for (index, value) in [12, length, 24, 0, 65536, 65536].enumerated() {
                put(end + index * 4, value)
            }
            output.replaceSubrange(end + 24..<end + 24 + Self.hook.count, with: Self.hook)
        }
        return output
    }
}
