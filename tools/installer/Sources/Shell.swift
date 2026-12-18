import Darwin
import Foundation

/// The PATH a GUI app gets from launchd. Commands behave the same whether the
/// app is double-clicked or started from Terminal.
let systemPath = "/usr/bin:/bin:/usr/sbin:/sbin"

struct CommandResult: Sendable {
    let status: Int32
    let output: String
    var ok: Bool { status == 0 }
}

func commandEnvironment() -> [String: String] {
    var environment = ProcessInfo.processInfo.environment
    environment["PATH"] = systemPath
    return environment
}

/// Runs a short command and returns its combined stdout and stderr.
func runCommand(_ executable: String, _ arguments: [String]) -> CommandResult {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: executable)
    process.arguments = arguments
    process.environment = commandEnvironment()
    process.standardInput = FileHandle.nullDevice
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = pipe
    do {
        try process.run()
    } catch {
        return CommandResult(status: -1, output: error.localizedDescription)
    }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    return CommandResult(status: process.terminationStatus, output: String(decoding: data, as: UTF8.self))
}
