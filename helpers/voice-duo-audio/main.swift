// voice-duo-audio: macOS audio helper for voice-duo.
//
// Modes:
//
// playrec (echo test): play a WAV file through the default output while recording the default microphone, with
// Apple's voice processing (echo cancellation) on or off. Writes a 16-bit mono WAV and prints a JSON summary.
//   voice-duo-audio playrec --play <in.wav> --record <out.wav> [--vp on|off] [--lead 1.0] [--tail 1.5]
//
// stream (live session): framed binary messages on stdin and stdout. Each frame is a 1-byte type, a 4-byte
// little-endian payload length, then the payload.
//   stdout  R  JSON: ready, with device info
//           W  macOS is asking the user for microphone access
//           D  microphone access is denied; the helper exits
//           M  microphone audio, 16-bit little-endian PCM, 16 kHz mono (echo-cancelled when --vp on)
//           X  JSON: playback flushed; frames of the flushed stream that were actually played
//   stdin   A  speaker audio to play, 16-bit little-endian PCM, 24 kHz mono
//           F  flush: stop playback at once and drop queued audio (barge-in)
//           Q  quit
//   voice-duo-audio stream [--vp on|off]

import AVFoundation
import Foundation

struct PlayRecOptions {
    var playPath = ""
    var recordPath = ""
    var voiceProcessing = true
    var leadSeconds = 1.0
    var tailSeconds = 1.5
}

enum HelperError: Error, CustomStringConvertible {
    case usage(String)
    case format(String)

    var description: String {
        switch self {
        case .usage(let message): return "usage error: \(message)"
        case .format(let message): return "format error: \(message)"
        }
    }
}

func parsePlayRec(_ args: ArraySlice<String>) throws -> PlayRecOptions {
    var options = PlayRecOptions()
    var iterator = args.makeIterator()
    while let flag = iterator.next() {
        guard let value = iterator.next() else { throw HelperError.usage("missing value for \(flag)") }
        switch flag {
        case "--play": options.playPath = value
        case "--record": options.recordPath = value
        case "--vp": options.voiceProcessing = (value == "on")
        case "--lead": options.leadSeconds = Double(value) ?? options.leadSeconds
        case "--tail": options.tailSeconds = Double(value) ?? options.tailSeconds
        default: throw HelperError.usage("unknown flag \(flag)")
        }
    }
    if options.playPath.isEmpty || options.recordPath.isEmpty {
        throw HelperError.usage("--play and --record are required")
    }
    return options
}

/// Plays `playPath` while recording the microphone; returns a summary for the caller.
func runPlayRec(_ options: PlayRecOptions) throws -> [String: Any] {
    let engine = AVAudioEngine()
    let input = engine.inputNode
    // Create the output side of the graph before enabling voice processing; enabling it on a graph without an
    // initialized output node fails with kAudioUnitErr_FailedInitialization (-10875).
    let output = engine.outputNode
    let mixer = engine.mainMixerNode
    if options.voiceProcessing {
        // Enabling voice processing on the input node also enables it on the output node, which gives the
        // echo canceller the reference signal of everything this engine plays.
        try input.setVoiceProcessingEnabled(true)
    }
    engine.connect(mixer, to: output, format: output.outputFormat(forBus: 0))

    let source = try AVAudioFile(forReading: URL(fileURLWithPath: options.playPath))
    let player = AVAudioPlayerNode()
    engine.attach(player)
    engine.connect(player, to: mixer, format: source.processingFormat)

    let inputFormat = input.outputFormat(forBus: 0)
    guard inputFormat.channelCount >= 1 else { throw HelperError.format("input has no channels") }
    guard let monoFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: inputFormat.sampleRate, channels: 1, interleaved: false)
    else { throw HelperError.format("cannot build mono format") }

    let fileSettings: [String: Any] = [
        AVFormatIDKey: kAudioFormatLinearPCM,
        AVSampleRateKey: inputFormat.sampleRate,
        AVNumberOfChannelsKey: 1,
        AVLinearPCMBitDepthKey: 16,
        AVLinearPCMIsFloatKey: false,
        AVLinearPCMIsBigEndianKey: false,
    ]
    let recording = try AVAudioFile(
        forWriting: URL(fileURLWithPath: options.recordPath), settings: fileSettings,
        commonFormat: .pcmFormatFloat32, interleaved: false)

    // Keep channel 0 only: with voice processing on, the input can report several channels.
    input.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { buffer, _ in
        guard let channels = buffer.floatChannelData,
              let mono = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: buffer.frameLength),
              let monoData = mono.floatChannelData
        else { return }
        mono.frameLength = buffer.frameLength
        memcpy(monoData[0], channels[0], Int(buffer.frameLength) * MemoryLayout<Float>.size)
        try? recording.write(from: mono)
    }

    engine.prepare()
    try engine.start()

    // Quiet lead-in gives the analysis a noise baseline before playback starts.
    Thread.sleep(forTimeInterval: options.leadSeconds)
    let finished = DispatchSemaphore(value: 0)
    player.scheduleFile(source, at: nil, completionCallbackType: .dataPlayedBack) { _ in finished.signal() }
    player.play()
    finished.wait()
    Thread.sleep(forTimeInterval: options.tailSeconds)

    input.removeTap(onBus: 0)
    engine.stop()

    let playedSeconds = Double(source.length) / source.processingFormat.sampleRate
    return [
        "voice_processing": options.voiceProcessing,
        "input_sample_rate": inputFormat.sampleRate,
        "input_channels": Int(inputFormat.channelCount),
        "lead_seconds": options.leadSeconds,
        "played_seconds": playedSeconds,
        "tail_seconds": options.tailSeconds,
        "record_path": options.recordPath,
    ]
}

func main() -> Int32 {
    let args = CommandLine.arguments
    guard args.count >= 2 else {
        FileHandle.standardError.write("usage: voice-duo-audio playrec|stream [options]\n".data(using: .utf8)!)
        return 2
    }
    do {
        switch args[1] {
        case "playrec":
            let summary = try runPlayRec(try parsePlayRec(args.dropFirst(2)))
            let json = try JSONSerialization.data(withJSONObject: summary, options: [.sortedKeys])
            FileHandle.standardOutput.write(json)
            FileHandle.standardOutput.write("\n".data(using: .utf8)!)
            return 0
        case "stream":
            let voiceProcessing = !(args.count >= 4 && args[2] == "--vp" && args[3] == "off")
            try StreamSession(voiceProcessing: voiceProcessing).run()
            return 0
        default:
            throw HelperError.usage("unknown mode \(args[1])")
        }
    } catch {
        FileHandle.standardError.write("voice-duo-audio: \(error)\n".data(using: .utf8)!)
        return 1
    }
}

/// Full-duplex streaming bridge between the microphone/speaker and a parent process (see the header).
final class StreamSession {
    static let micRate = 16_000.0
    static let speakerRate = 24_000.0

    private let voiceProcessing: Bool
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let writeQueue = DispatchQueue(label: "voice-duo-audio.stdout")
    private let stdout = FileHandle.standardOutput
    private let speakerFormat: AVAudioFormat
    private let micFormat: AVAudioFormat
    private var scheduledFrames: Int64 = 0

    init(voiceProcessing: Bool) {
        self.voiceProcessing = voiceProcessing
        speakerFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: Self.speakerRate, channels: 1, interleaved: false)!
        micFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16, sampleRate: Self.micRate, channels: 1, interleaved: true)!
    }

    /// Ask for microphone access before opening it: without access macOS delivers silence and no error.
    private func microphoneAllowed() -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            return true
        case .notDetermined:
            emit(type: "W", payload: Data())
            let answered = DispatchSemaphore(value: 0)
            var allowed = false
            AVCaptureDevice.requestAccess(for: .audio) { granted in
                allowed = granted
                answered.signal()
            }
            answered.wait()
            return allowed
        default:
            return false
        }
    }

    func run() throws {
        guard microphoneAllowed() else {
            emit(type: "D", payload: Data())
            writeQueue.sync {}
            return
        }
        let input = engine.inputNode
        let output = engine.outputNode
        let mixer = engine.mainMixerNode
        if voiceProcessing { try input.setVoiceProcessingEnabled(true) }
        engine.connect(mixer, to: output, format: output.outputFormat(forBus: 0))
        engine.attach(player)
        engine.connect(player, to: mixer, format: speakerFormat)

        let inputFormat = input.outputFormat(forBus: 0)
        guard let monoIn = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: inputFormat.sampleRate, channels: 1, interleaved: false),
            let converter = AVAudioConverter(from: monoIn, to: micFormat)
        else { throw HelperError.format("cannot build microphone converter") }

        input.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { [weak self] buffer, _ in
            self?.handleMic(buffer, monoIn: monoIn, converter: converter)
        }
        engine.prepare()
        try engine.start()
        player.play()

        let info: [String: Any] = [
            "voice_processing": voiceProcessing,
            "input_sample_rate": inputFormat.sampleRate,
            "input_channels": Int(inputFormat.channelCount),
        ]
        emit(type: "R", payload: try JSONSerialization.data(withJSONObject: info, options: [.sortedKeys]))
        readCommands()  // blocks until Q or end of stdin
        input.removeTap(onBus: 0)
        player.stop()
        engine.stop()
    }

    private func handleMic(_ buffer: AVAudioPCMBuffer, monoIn: AVAudioFormat, converter: AVAudioConverter) {
        guard let channels = buffer.floatChannelData,
              let mono = AVAudioPCMBuffer(pcmFormat: monoIn, frameCapacity: buffer.frameLength),
              let monoData = mono.floatChannelData
        else { return }
        mono.frameLength = buffer.frameLength
        memcpy(monoData[0], channels[0], Int(buffer.frameLength) * MemoryLayout<Float>.size)

        let ratio = micFormat.sampleRate / monoIn.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 16
        guard let out = AVAudioPCMBuffer(pcmFormat: micFormat, frameCapacity: capacity) else { return }
        var consumed = false
        var error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if consumed {
                status.pointee = .noDataNow
                return nil
            }
            consumed = true
            status.pointee = .haveData
            return mono
        }
        guard error == nil, out.frameLength > 0, let samples = out.int16ChannelData else { return }
        let bytes = Data(bytes: samples[0], count: Int(out.frameLength) * MemoryLayout<Int16>.size)
        emit(type: "M", payload: bytes)
    }

    private func emit(type: Character, payload: Data) {
        var frame = Data([type.asciiValue!])
        var length = UInt32(payload.count).littleEndian
        frame.append(Data(bytes: &length, count: 4))
        frame.append(payload)
        writeQueue.async { [stdout] in stdout.write(frame) }
    }

    private func readCommands() {
        let stdin = FileHandle.standardInput
        while true {
            let header = stdin.readData(ofLength: 5)
            if header.count < 5 { return }
            let type = Character(UnicodeScalar(header[header.startIndex]))
            let length = header.dropFirst().withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }.littleEndian
            let payload = length > 0 ? stdin.readData(ofLength: Int(length)) : Data()
            if payload.count < Int(length) { return }
            switch type {
            case "A": play(pcm16: payload)
            case "F": flush()
            case "Q": return
            default: continue
            }
        }
    }

    private func play(pcm16: Data) {
        let frames = pcm16.count / MemoryLayout<Int16>.size
        guard frames > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: speakerFormat, frameCapacity: AVAudioFrameCount(frames)),
              let out = buffer.floatChannelData
        else { return }
        buffer.frameLength = AVAudioFrameCount(frames)
        pcm16.withUnsafeBytes { raw in
            let samples = raw.bindMemory(to: Int16.self)
            for i in 0..<frames { out[0][i] = Float(Int16(littleEndian: samples[i])) / 32768.0 }
        }
        scheduledFrames += Int64(frames)
        player.scheduleBuffer(buffer, completionHandler: nil)
    }

    private func flush() {
        var played: Int64 = 0
        if let nodeTime = player.lastRenderTime, let playerTime = player.playerTime(forNodeTime: nodeTime) {
            played = max(0, playerTime.sampleTime)
        }
        let scheduled = scheduledFrames
        player.stop()  // drops queued buffers
        player.play()
        scheduledFrames = 0
        let info: [String: Any] = ["played_frames": min(played, scheduled), "scheduled_frames": scheduled]
        if let json = try? JSONSerialization.data(withJSONObject: info, options: [.sortedKeys]) {
            emit(type: "X", payload: json)
        }
    }
}

exit(main())
