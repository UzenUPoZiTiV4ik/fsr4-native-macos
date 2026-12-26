// SPDX-License-Identifier: MIT
// Release tool for updates.py. The private key only travels through stdin and stdout.
import CryptoKit
import Foundation

struct Envelope: Encodable { let payload: Data, signature: Data }

func privateKey(_ text: Substring?) throws -> Curve25519.Signing.PrivateKey {
    guard let text, let data = Data(base64Encoded: String(text)) else { throw CocoaError(.coderInvalidValue) }
    return try Curve25519.Signing.PrivateKey(rawRepresentation: data)
}

let input = CommandLine.arguments.last == "generate" ? "" : String(decoding: FileHandle.standardInput.readDataToEndOfFile(), as: UTF8.self)
let parts = input.split(separator: "\n", maxSplits: 1, omittingEmptySubsequences: false)
switch CommandLine.arguments.last {
case "generate":
    print(Curve25519.Signing.PrivateKey().rawRepresentation.base64EncodedString())
case "public":
    print(try privateKey(parts.first).publicKey.rawRepresentation.base64EncodedString())
case "sign":
    let payload = Data((parts.count > 1 ? String(parts[1]) : "").utf8)
    let envelope = Envelope(payload: payload, signature: try privateKey(parts.first).signature(for: payload))
    print(String(decoding: try JSONEncoder().encode(envelope), as: UTF8.self))
default:
    FileHandle.standardError.write(Data("Usage: UpdateSigner generate|public|sign\n".utf8))
    exit(2)
}
