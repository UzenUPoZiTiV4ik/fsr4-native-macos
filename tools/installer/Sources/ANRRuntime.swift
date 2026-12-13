import CryptoKit
import Foundation

/// Import only the flat output of tools/anr/prepare.py. Never execute code from the selected folder.
enum ANRRuntime {
    enum Failure: Error { case invalid, unmanaged }

    private struct Manifest: Decodable {
        struct Asset: Decodable { let bytes: Int; let sha256: String }
        struct Encoding: Decodable { let weights, program: String }
        let schema, release, backend, checkpoint_id, metallib: String
        let metallib_mpp: String?
        let source_kernels_sha256, source_kernels_portable_sha256: String
        let files: [String: Asset]
        let encodings: [String: Encoding]

        // Match the V.B20 source and weight pins in tools/anr/manifest.py.
        func validate() throws {
            let checkpoint: String
            let prefixes: [String: String]
            switch backend {
            case "packed":
                checkpoint = "b7481951e4f54e4f2d534ec41c8f3d8e721f4fd22839d2ba2bd236cbd28bea64"
                prefixes = ["pq10": "781148c820e87ac6", "srgb8": "15e6cbe88e0d5633", "scrgb16": "5627f40cadb51a34"]
            case "dp4a":
                checkpoint = "bef1b3e76649887e6cb36f178a3011752d51b4e868f22e70f7c4a5a8d62408f4"
                prefixes = ["pq10": "10c219f7fc7fdf4a", "srgb8": "6c1d6d46d8db2f71", "scrgb16": "02921ad73599d27f"]
            default: throw Failure.invalid
            }
            guard schema == "fsr4_anr_runtime_v2", release == "FG-V.B20", checkpoint_id == checkpoint,
                  source_kernels_sha256 == "15b864a39495d8d9a0a92cb3799928055e6b9e5d1ad4136233f818570a2d2876",
                  source_kernels_portable_sha256 == "d41b9a87806d8529f18c898a83c4e4a83e720b3e1cafbece7daf06175fa622a2",
                  metallib == "kernels.metallib", encodings.count == prefixes.count else { throw Failure.invalid }
            var expected: Set<String> = [metallib]
            if let metallib_mpp {
                guard metallib_mpp == "kernels_mpp.metallib" else { throw Failure.invalid }
                expected.insert(metallib_mpp)
            }
            for (name, prefix) in prefixes {
                guard let entry = encodings[name], entry.program == "program_\(name).json",
                      entry.weights == "weights_\(name).bin",
                      files[entry.weights]?.sha256.hasPrefix(prefix) == true else { throw Failure.invalid }
                expected.formUnion([entry.program, entry.weights])
            }
            guard Set(files.keys) == expected else { throw Failure.invalid }
        }
    }

    private static func read(_ url: URL) throws -> Data {
        let attr = try FileManager.default.attributesOfItem(atPath: url.path)
        guard attr[.type] as? FileAttributeType == .typeRegular,
              let size = attr[.size] as? Int, (1...32*1024*1024).contains(size) else { throw Failure.invalid }
        return try Data(contentsOf: url)
    }

    static func install(from source: URL, into directory: URL) throws {
        let fm = FileManager.default
        let data = try read(source.appendingPathComponent("manifest.json"))
        let manifest = try JSONDecoder().decode(Manifest.self, from: data)
        try manifest.validate()
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        let current = directory.appendingPathComponent("current")
        if let previous = try? fm.destinationOfSymbolicLink(atPath: current.path) {
            guard previous.hasPrefix("runtime-"), !previous.contains("/") else { throw Failure.unmanaged }
        } else if fm.fileExists(atPath: current.path) { throw Failure.unmanaged }

        let id = UUID().uuidString
        let stage = directory.appendingPathComponent("runtime-" + id)
        let link = directory.appendingPathComponent("." + id)
        try fm.createDirectory(at: stage, withIntermediateDirectories: false)
        do {
            for (name, asset) in manifest.files {
                let bytes = try read(source.appendingPathComponent(name))
                guard bytes.count == asset.bytes,
                      SHA256.hash(data: bytes).map({ String(format: "%02x", $0) }).joined() == asset.sha256
                else { throw Failure.invalid }
                try bytes.write(to: stage.appendingPathComponent(name))
            }
            try data.write(to: stage.appendingPathComponent("manifest.json"))
            // Running games retain their resolved directory when a new import becomes current.
            try fm.createSymbolicLink(atPath: link.path, withDestinationPath: stage.lastPathComponent)
            defer { try? fm.removeItem(at: link) }
            guard rename(link.path, current.path) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        } catch {
            try? fm.removeItem(at: stage)
            throw error
        }
    }
}
