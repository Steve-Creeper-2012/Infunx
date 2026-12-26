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

/// Offscreen rasterization with full render-pipeline state:
///   - optional 4x4 column-major transform matrix (bound at buffer(1) when present)
///   - depth buffer + depth test (optional)
///   - primitive type: 0 = triangle, 1 = line, 2 = point
///   - cull mode: 0 = none, 1 = back, 2 = front
/// Output: BGRA8 pixels read back into `outPixels`.
@_cdecl("infunx_metal_render")
public func infunx_metal_render(
    _ vsMsl: UnsafePointer<CChar>,
    _ fsMsl: UnsafePointer<CChar>,
    _ verts: UnsafeRawPointer,
    _ vertBytes: Int,
    _ mvp: UnsafeRawPointer?,
    _ mvpBytes: Int,
    _ outPixels: UnsafeMutableRawPointer,
    _ width: Int32,
    _ height: Int32,
    _ vertexCount: Int32,
    _ depthEnabled: Int32,
    _ primType: Int32,
    _ cullMode: Int32
) {
    guard let dev = MTLCreateSystemDefaultDevice() else {
        fputs("[infunx] no Metal device\n", stderr); return
    }
    let vsLib: MTLLibrary, fsLib: MTLLibrary
    do {
        vsLib = try dev.makeLibrary(source: String(cString: vsMsl), options: nil)
        fsLib = try dev.makeLibrary(source: String(cString: fsMsl), options: nil)
    } catch {
        fputs("[infunx] render MSL compile error: \(error)\n", stderr); return
    }
    let useDepth = depthEnabled != 0
    let desc = MTLRenderPipelineDescriptor()
    desc.vertexFunction = vsLib.makeFunction(name: "vs") ?? vsLib.makeFunction(name: "vs_")
    desc.fragmentFunction = fsLib.makeFunction(name: "fs") ?? fsLib.makeFunction(name: "fs_")
    desc.colorAttachments[0].pixelFormat = .bgra8Unorm
    if useDepth { desc.depthAttachmentPixelFormat = .depth32Float }
    let pipe: MTLRenderPipelineState
    do { pipe = try dev.makeRenderPipelineState(descriptor: desc) }
    catch { fputs("[infunx] render pipeline error: \(error)\n", stderr); return }

    let w = Int(width), h = Int(height)
    let texDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
    texDesc.usage = [.renderTarget, .shaderRead]
    texDesc.storageMode = .shared
    let tex = dev.makeTexture(descriptor: texDesc)!
    let vertBuf = dev.makeBuffer(bytes: verts, length: max(vertBytes, 4), options: .storageModeShared)!
    let sizesBuf = dev.makeBuffer(length: 64, options: .storageModeShared)!

    let pass = MTLRenderPassDescriptor()
    pass.colorAttachments[0].texture = tex
    pass.colorAttachments[0].loadAction = .clear
    pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
    pass.colorAttachments[0].storeAction = .store
    if useDepth {
        let dDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: w, height: h, mipmapped: false)
        dDesc.usage = [.renderTarget]
        dDesc.storageMode = .private
        let depthTex = dev.makeTexture(descriptor: dDesc)!
        pass.depthAttachment.texture = depthTex
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.depthAttachment.clearDepth = 1.0
    }

    let dsDesc = MTLDepthStencilDescriptor()
    dsDesc.depthCompareFunction = .lessEqual
    dsDesc.isDepthWriteEnabled = useDepth
    let dsState = dev.makeDepthStencilState(descriptor: dsDesc)!

    let q = dev.makeCommandQueue()!
    let cmd = q.makeCommandBuffer()!
    let enc = cmd.makeRenderCommandEncoder(descriptor: pass)!
    enc.setRenderPipelineState(pipe)
    if useDepth { enc.setDepthStencilState(dsState) }
    enc.setVertexBuffer(vertBuf, offset: 0, index: 0)
    var nextIdx = 1
    if let mvp = mvp, mvpBytes > 0 {
        let mvpBuf = dev.makeBuffer(bytes: mvp, length: mvpBytes, options: .storageModeShared)!
        enc.setVertexBuffer(mvpBuf, offset: 0, index: 1)
        nextIdx = 2
    }
    enc.setVertexBuffer(sizesBuf, offset: 0, index: nextIdx)
    switch cullMode {
    case 1: enc.setCullMode(.back)
    case 2: enc.setCullMode(.front)
    default: enc.setCullMode(.none)
    }
    let prim: MTLPrimitiveType = primType == 1 ? .line : (primType == 2 ? .point : .triangle)
    enc.drawPrimitives(type: prim, vertexStart: 0, vertexCount: Int(vertexCount))
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    if let err = cmd.error { fputs("[infunx] render GPU error: \(err)\n", stderr); return }
    tex.getBytes(outPixels, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
}
