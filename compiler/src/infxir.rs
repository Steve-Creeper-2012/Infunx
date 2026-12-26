//! infxir container: mode-2 artifact (CPU compiled, GPU kept as vooda source).
//!
//! Layout (little-endian):
//!   magic     : 8 bytes  "INFXIR\0\0"
//!   version   : u32      = 1
//!   cpu_len   : u64      length of CPU native binary segment
//!   n_shaders : u32      number of vooda source segments
//!   manifest  : [manifest_len u32][manifest JSON bytes]
//!   cpu_bin   : cpu_len bytes (host native executable)
//!   shaders   : n_shaders segments, each [name_len u32][stage_len u32][src_len u64][name][stage][src]
//!
//! The CPU segment is bound to OS + CPU arch; the vooda source segments are
//! compiled on the target machine according to its GPU capability/extension.

use crate::{Kernel, Stage};
use std::collections::BTreeMap;

const MAGIC: &[u8; 8] = b"INFXIR\0\0";
const VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub struct ShaderSource {
    pub name: String,
    pub stage: Stage,
    pub source: String,
}

#[derive(Debug, Clone)]
pub struct Infxir {
    pub cpu_bin: Vec<u8>,
    pub shaders: Vec<ShaderSource>,
    pub meta: BTreeMap<String, String>,
}

fn push_u32(out: &mut Vec<u8>, v: u32) { out.extend_from_slice(&v.to_le_bytes()); }
fn push_u64(out: &mut Vec<u8>, v: u64) { out.extend_from_slice(&v.to_le_bytes()); }

fn take_u32(b: &[u8], p: &mut usize) -> Result<u32, String> {
    if *p + 4 > b.len() { return Err("truncated u32".into()); }
    let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
    *p += 4; Ok(v)
}
fn take_u64(b: &[u8], p: &mut usize) -> Result<u64, String> {
    if *p + 8 > b.len() { return Err("truncated u64".into()); }
    let v = u64::from_le_bytes(b[*p..*p + 8].try_into().unwrap());
    *p += 8; Ok(v)
}
fn take_bytes<'a>(b: &'a [u8], p: &mut usize, n: usize) -> Result<&'a [u8], String> {
    if *p + n > b.len() { return Err("truncated bytes".into()); }
    let s = &b[*p..*p + n]; *p += n; Ok(s)
}

fn stage_str(s: Stage) -> &'static str {
    match s {
        Stage::Compute => "gpu", Stage::Vertex => "vertex", Stage::Fragment => "fragment",
        Stage::Mesh => "mesh", Stage::RayGen => "raygen", Stage::Hit => "hit", Stage::Miss => "miss",
    }
}

fn stage_from_str(s: &str) -> Result<Stage, String> {
    Stage::from_keyword(s).ok_or_else(|| format!("unknown stage: {}", s))
}

/// Build an infxir container from a CPU native binary and the vooda source segments.
pub fn pack(cpu_bin: &[u8], shaders: &[ShaderSource], meta: &BTreeMap<String, String>) -> Vec<u8> {
    // Minimal JSON manifest (no serde dependency).
    let mut manifest = String::from("{");
    for (i, (k, v)) in meta.iter().enumerate() {
        if i > 0 { manifest.push(','); }
        manifest.push_str(&format!("\"{}\":\"{}\"", k, v));
    }
    manifest.push('}');
    let mbytes = manifest.as_bytes();

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    push_u32(&mut out, VERSION);
    push_u64(&mut out, cpu_bin.len() as u64);
    push_u32(&mut out, shaders.len() as u32);
    push_u32(&mut out, mbytes.len() as u32);
    out.extend_from_slice(mbytes);
    out.extend_from_slice(cpu_bin);
    for sh in shaders {
        let nm = sh.name.as_bytes();
        let st = stage_str(sh.stage).as_bytes();
        let src = sh.source.as_bytes();
        push_u32(&mut out, nm.len() as u32);
        push_u32(&mut out, st.len() as u32);
        push_u64(&mut out, src.len() as u64);
        out.extend_from_slice(nm);
        out.extend_from_slice(st);
        out.extend_from_slice(src);
    }
    out
}

/// Parse an infxir container.
pub fn unpack(bytes: &[u8]) -> Result<Infxir, String> {
    if bytes.len() < 8 || &bytes[0..8] != MAGIC { return Err("bad infxir magic".into()); }
    let mut p = 8usize;
    let version = take_u32(bytes, &mut p)?;
    if version != VERSION { return Err(format!("unsupported infxir version {}", version)); }
    let cpu_len = take_u64(bytes, &mut p)? as usize;
    let n_shaders = take_u32(bytes, &mut p)? as usize;
    let mlen = take_u32(bytes, &mut p)? as usize;
    let manifest = std::str::from_utf8(take_bytes(bytes, &mut p, mlen)?)
        .map_err(|e| format!("manifest utf8: {}", e))?;
    let mut meta = BTreeMap::new();
    if manifest.len() > 2 {
        for pair in manifest.trim_matches(|c| c == '{' || c == '}').split(',') {
            let mut kv = pair.splitn(2, ':');
            let k = kv.next().unwrap_or("").trim_matches('"');
            let v = kv.next().unwrap_or("").trim_matches('"');
            if !k.is_empty() { meta.insert(k.to_string(), v.to_string()); }
        }
    }
    let cpu_bin = take_bytes(bytes, &mut p, cpu_len)?.to_vec();
    let mut shaders = Vec::new();
    for _ in 0..n_shaders {
        let nl = take_u32(bytes, &mut p)? as usize;
        let sl = take_u32(bytes, &mut p)? as usize;
        let srcl = take_u64(bytes, &mut p)? as usize;
        let name = std::str::from_utf8(take_bytes(bytes, &mut p, nl)?).map_err(|e| e.to_string())?.to_string();
        let stage = stage_from_str(std::str::from_utf8(take_bytes(bytes, &mut p, sl)?).map_err(|e| e.to_string())?)?;
        let source = std::str::from_utf8(take_bytes(bytes, &mut p, srcl)?).map_err(|e| e.to_string())?.to_string();
        shaders.push(ShaderSource { name, stage, source });
    }
    Ok(Infxir { cpu_bin, shaders, meta })
}

/// Extract vooda source segments from parsed kernels (raw source text per shader).
pub fn shaders_from_kernels(kernels: &[Kernel]) -> Vec<ShaderSource> {
    kernels.iter().map(|k| ShaderSource {
        name: k.name.clone(),
        stage: k.stage,
        source: k.raw_source.clone(),
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_kernels;

    #[test]
    fn pack_unpack_roundtrip() {
        let (ks, _) = parse_kernels("gpu fn f(o: &mut [f32]) { o[0]=1.0; }\n").unwrap();
        let mut meta = BTreeMap::new();
        meta.insert("os".into(), "macos".into());
        meta.insert("arch".into(), "x86_64".into());
        let shaders = shaders_from_kernels(&ks);
        let blob = pack(b"\xcf\xfa\xed\xfeFAKE_MACHO", &shaders, &meta);
        let ir = unpack(&blob).unwrap();
        assert_eq!(ir.cpu_bin, b"\xcf\xfa\xed\xfeFAKE_MACHO");
        assert_eq!(ir.shaders.len(), 1);
        assert_eq!(ir.shaders[0].name, "f");
        assert_eq!(ir.shaders[0].stage, Stage::Compute);
        assert!(ir.shaders[0].source.contains("gpu fn f"));
        assert_eq!(ir.meta.get("os").unwrap(), "macos");
    }

    #[test]
    fn rejects_bad_magic() {
        assert!(unpack(b"NOT_INFX").is_err());
    }
}
