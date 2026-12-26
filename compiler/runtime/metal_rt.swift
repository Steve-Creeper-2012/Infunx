// Infunx Metal runtime — executes a compiled vooda kernel on the GPU.
// Exposes a C ABI so the generated Rust program can submit kernels via FFI.
// Buffer index layout matches naga's MSL output:
//   [0..S-1] storage buffers (slice params in declaration order)
//   [S]      uniform scalar-params buffer
//   [S+1]    _mslBufferSizes placeholder (unused with Unchecked bounds policy)
//
// Two launch paths:
//   - infunx_metal_launch     : takes MSL source (dev / infxir mode, compiles on host)
//   - infunx_metal_launch_lib : takes serialized metallib bytes (full mode, no compile)
//   - infunx_metal_compile    : offline MSL -> metallib serializer (build tool)

import Metal
import Foundation
import Dispatch

private func findFunction(_ lib: MTLLibrary, _ name: String) -> MTLFunction? {
    // naga may suffix the MSL entry point with "_" (e.g. copy3 -> copy3_).
    return lib.makeFunction(name: name) ?? lib.makeFunction(name: name + "_")
}

private func launchLibrary(
    _ lib: MTLLibrary,
    _ kernelName: String,
    _ bufs: UnsafePointer<UnsafeMutableRawPointer?>,
    _ lens: UnsafePointer<Int>,
    _ isOutput: UnsafePointer<UInt8>,
    _ nBufs: Int32,
    _ scalarBytes: UnsafeRawPointer?,
    _ scalarLen: Int,
    _ grid: UInt32,
    _ wgSize: UInt32
) {
    guard let dev = MTLCreateSystemDefaultDevice() else {
        fputs("[infunx] no Metal device\n", stderr); return
    }
    guard let entry = findFunction(lib, kernelName) else {
        fputs("[infunx] MSL function not found: \(kernelName)\n", stderr); return
    }
    let pipe: MTLComputePipelineState
    do { pipe = try dev.makeComputePipelineState(function: entry) }
    catch { fputs("[infunx] pipeline error: \(error)\n", stderr); return }
    let q = dev.makeCommandQueue()!

    let cmd = q.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!

    var mtlBufs: [MTLBuffer] = []
    for i in 0..<Int(nBufs) {
        let len = lens[i] > 0 ? lens[i] : 4
        let buf: MTLBuffer
        if isOutput[i] != 0 {
            buf = dev.makeBuffer(length: len, options: .storageModeShared)!
        } else {
            buf = dev.makeBuffer(bytes: bufs[i]!, length: len, options: .storageModeShared)!
        }
        mtlBufs.append(buf)
        enc.setBuffer(buf, offset: 0, index: i)
    }
    let scalarIdx = Int(nBufs)
    let scalarBuf: MTLBuffer
    if let sb = scalarBytes, scalarLen > 0 {
        scalarBuf = dev.makeBuffer(bytes: sb, length: scalarLen, options: .storageModeShared)!
    } else {
        var zero: UInt32 = 0
        scalarBuf = dev.makeBuffer(bytes: &zero, length: 4, options: .storageModeShared)!
    }
    enc.setBuffer(scalarBuf, offset: 0, index: scalarIdx)
    var sizes = [UInt32](repeating: 0, count: 3)
    let sizesBuf = dev.makeBuffer(bytes: &sizes, length: sizes.count * 4, options: .storageModeShared)!
    enc.setBuffer(sizesBuf, offset: 0, index: scalarIdx + 1)

    enc.setComputePipelineState(pipe)
    enc.dispatchThreads(
        MTLSize(width: Int(grid), height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: Int(wgSize), height: 1, depth: 1)
    )
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()

    if let err = cmd.error {
        fputs("[infunx] GPU error: \(err)\n", stderr); return
    }
    for i in 0..<Int(nBufs) where isOutput[i] != 0 {
        let len = lens[i]
        if len > 0, let dst = bufs[i] {
            memcpy(dst, mtlBufs[i].contents(), len)
        }
    }
}

@_cdecl("infunx_metal_launch")
public func infunx_metal_launch(
    _ msl: UnsafePointer<CChar>,
    _ kernelName: UnsafePointer<CChar>,
    _ bufs: UnsafePointer<UnsafeMutableRawPointer?>,
    _ lens: UnsafePointer<Int>,
    _ isOutput: UnsafePointer<UInt8>,
    _ nBufs: Int32,
    _ scalarBytes: UnsafeRawPointer?,
    _ scalarLen: Int,
    _ grid: UInt32,
    _ wgSize: UInt32
) {
    guard let dev = MTLCreateSystemDefaultDevice() else {
        fputs("[infunx] no Metal device\n", stderr); return
    }
    let lib: MTLLibrary
    do { lib = try dev.makeLibrary(source: String(cString: msl), options: nil) }
    catch { fputs("[infunx] MSL compile error: \(error)\n", stderr); return }
    launchLibrary(lib, String(cString: kernelName), bufs, lens, isOutput, nBufs, scalarBytes, scalarLen, grid, wgSize)
}

@_cdecl("infunx_metal_launch_lib")
public func infunx_metal_launch_lib(
    _ libBytes: UnsafeRawPointer,
    _ libLen: Int,
    _ kernelName: UnsafePointer<CChar>,
    _ bufs: UnsafePointer<UnsafeMutableRawPointer?>,
    _ lens: UnsafePointer<Int>,
    _ isOutput: UnsafePointer<UInt8>,
    _ nBufs: Int32,
    _ scalarBytes: UnsafeRawPointer?,
    _ scalarLen: Int,
    _ grid: UInt32,
    _ wgSize: UInt32
) {
    let data = Data(bytes: libBytes, count: libLen)
    let dd = data.withUnsafeBytes { DispatchData(bytes: $0) }
    let lib: MTLLibrary
    do { lib = try MTLCreateSystemDefaultDevice()!.makeLibrary(data: dd) }
    catch { fputs("[infunx] metallib load error: \(error)\n", stderr); return }
    launchLibrary(lib, String(cString: kernelName), bufs, lens, isOutput, nBufs, scalarBytes, scalarLen, grid, wgSize)
}

/// Offline MSL -> metallib serializer. Writes serialized GPU machine code to `outPath`.
/// Returns 1 on success, 0 on failure.
@_cdecl("infunx_metal_compile")
public func infunx_metal_compile(
    _ msl: UnsafePointer<CChar>,
    _ outPath: UnsafePointer<CChar>
) -> Int32 {
    guard let dev = MTLCreateSystemDefaultDevice() else { return 0 }
    let lib: MTLLibrary
    do { lib = try dev.makeLibrary(source: String(cString: msl), options: nil) }
    catch { fputs("[infunx] MSL compile error: \(error)\n", stderr); return 0 }
    let url = URL(fileURLWithPath: String(cString: outPath)) as NSURL
    var err: NSError?
    let ok = withUnsafeMutablePointer(to: &err) { ep in
        lib.perform(NSSelectorFromString("serializeToURL:error:"), with: url, with: ep)
    }
    if ok == nil {
        fputs("[infunx] metallib serialize error: \(String(describing: err))\n", stderr)
        return 0
    }
    return 1
}
