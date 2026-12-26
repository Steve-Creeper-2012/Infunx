// Infunx Metal runtime — executes a compiled vooda kernel (MSL) on the GPU.
// Exposes a C ABI so the generated Rust program can submit kernels via FFI.
// Buffer index layout matches naga's MSL output:
//   [0..S-1] storage buffers (slice params in declaration order)
//   [S]      uniform scalar-params buffer
//   [S+1]    _mslBufferSizes placeholder (unused with Unchecked bounds policy)

import Metal
import Foundation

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
    let source = String(cString: msl)
    let lib: MTLLibrary
    do { lib = try dev.makeLibrary(source: source, options: nil) }
    catch {
        fputs("[infunx] MSL compile error: \(error)\n", stderr); return
    }
    // naga may suffix the MSL entry point with "_" (e.g. copy3 -> copy3_).
    let requested = String(cString: kernelName)
    let fn = lib.makeFunction(name: requested) ?? lib.makeFunction(name: requested + "_")
    guard let entry = fn else {
        fputs("[infunx] MSL function not found: \(requested)\n", stderr); return
    }
    let pipe = try! dev.makeComputePipelineState(function: entry)
    let q = dev.makeCommandQueue()!

    let cmd = q.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!

    var mtlBufs: [MTLBuffer] = []
    for i in 0..<Int(nBufs) {
        let len = lens[i] > 0 ? lens[i] : 4  // Metal dislikes zero-length buffers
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
    // Copy output buffers back to caller memory (shared storage mode).
    for i in 0..<Int(nBufs) where isOutput[i] != 0 {
        let len = lens[i]
        if len > 0, let dst = bufs[i] {
            memcpy(dst, mtlBufs[i].contents(), len)
        }
    }
}
