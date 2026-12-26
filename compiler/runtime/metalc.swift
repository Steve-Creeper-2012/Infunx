// Offline MSL -> metallib compiler tool (mode=full: precompile GPU machine code).
// Usage: metalc <input.metal> <output.metallib>
import Metal
import Foundation

let args = CommandLine.arguments
guard args.count >= 3 else {
    fputs("usage: metalc <input.metal> <output.metallib>\n", stderr)
    exit(2)
}
guard let dev = MTLCreateSystemDefaultDevice() else {
    fputs("[metalc] no Metal device\n", stderr); exit(1)
}
let msl: String
do { msl = try String(contentsOfFile: args[1], encoding: .utf8) }
catch { fputs("[metalc] read error: \(error)\n", stderr); exit(1) }
let lib: MTLLibrary
do { lib = try dev.makeLibrary(source: msl, options: nil) }
catch { fputs("[metalc] MSL compile error: \(error)\n", stderr); exit(1) }
let url = URL(fileURLWithPath: args[2]) as NSURL
var err: NSError?
let ok = withUnsafeMutablePointer(to: &err) { ep in
    lib.perform(NSSelectorFromString("serializeToURL:error:"), with: url, with: ep)
}
if ok == nil {
    fputs("[metalc] serialize error: \(String(describing: err))\n", stderr); exit(1)
}
