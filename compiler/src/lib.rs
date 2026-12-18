//! Infunx transpiler v0.1.
//!
//! Proves the pipeline: Infunx source -> Rust source (CPU backend) -> rustc -> runnable.
//! Scope: `gpu fn` declarations, `for x in slice` loops, built-in calls, plain Rust passthrough.
//! SPIR-V backend interface is reserved but not yet codegen'd.

/// Built-in function implementations injected into generated Rust.
/// v0.1 subset: sum, max, gaussian_blur, matmul, fft.
const RUNTIME: &str = r#"
// ---- injected vooda built-in runtime (CPU backend) ----
fn sum(s: &[f32]) -> f32 { s.iter().copied().sum() }
fn max(s: &[f32]) -> f32 { s.iter().copied().fold(f32::NEG_INFINITY, f32::max) }

fn gaussian_blur(s: &[f32], sigma: f32) -> Vec<f32> {
    if s.is_empty() { return Vec::new(); }
    let r = (sigma * 3.0).ceil() as isize;
    let mut kernel = Vec::new();
    let mut total = 0.0f32;
    for i in -r..=r {
        let w = (-(i as f32 * i as f32) / (2.0 * sigma * sigma)).exp();
        kernel.push(w); total += w;
    }
    for w in kernel.iter_mut() { *w /= total; }
    (0..s.len()).map(|c| {
        let mut acc = 0.0f32;
        for (k, &w) in kernel.iter().enumerate() {
            let idx = c as isize + k as isize - r;
            if idx >= 0 && idx < s.len() as isize { acc += s[idx as usize] * w; }
        }
        acc
    }).collect()
}

fn matmul(a: &[f32], b: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * n];
    for i in 0..n {
        for k in 0..n {
            let av = a[i * n + k];
            for j in 0..n { out[i * n + j] += av * b[k * n + j]; }
        }
    }
    out
}

fn fft(s: &[f32]) -> Vec<f32> {
    // v0.1 DFT (no optimization); SPIR-V backend will use FFT pattern.
    let n = s.len();
    let mut out = vec![0.0f32; 2 * n];
    for k in 0..n {
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for (j, &v) in s.iter().enumerate() {
            let angle = -2.0 * std::f32::consts::PI * k as f32 * j as f32 / n as f32;
            re += v * angle.cos(); im += v * angle.sin();
        }
        out[2 * k] = re; out[2 * k + 1] = im;
    }
    out
}
// ---- end runtime ----
"#;

fn count_braces(s: &str) -> i32 {
    s.chars().fold(0, |acc, c| match c {
        '{' => acc + 1,
        '}' => acc - 1,
        _ => acc,
    })
}

/// Convert `for x in slice {` to `for x in slice.iter_mut() {`
/// when slice is a simple identifier. v0.1 assumes GPU loops mutate elements.
fn convert_for(line: &str) -> String {
    let trimmed = line.trim_start();
    if !trimmed.starts_with("for ") { return line.to_string(); }
    let indent = &line[..line.len() - trimmed.len()];
    let body = trimmed.strip_prefix("for ").unwrap();
    let in_pos = match body.find(" in ") { Some(p) => p, None => return line.to_string() };
    let var = body[..in_pos].trim();
    let rest = &body[in_pos + 4..];
    let brace_pos = match rest.find('{') { Some(p) => p, None => return line.to_string() };
    let expr = rest[..brace_pos].trim();
    let tail = &rest[brace_pos..];
    let simple = !expr.is_empty()
        && expr.chars().all(|c| c.is_alphanumeric() || c == '_')
        && !expr.chars().next().unwrap().is_ascii_digit();
    if simple {
        format!("{}for {} in {}.iter_mut() {}", indent, var, expr, tail)
    } else {
        line.to_string()
    }
}

/// Transpile Infunx source into Rust source (CPU backend).
pub fn transpile(src: &str) -> Result<String, String> {
    let mut out = String::new();
    out.push_str(RUNTIME);
    out.push('\n');

    let mut lines = src.lines().peekable();
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if trimmed.starts_with("gpu fn ") {
            // Emit as ordinary Rust function.
            out.push_str(&line.replacen("gpu fn ", "fn ", 1));
            out.push('\n');
            let mut depth = count_braces(trimmed);
            while depth > 0 {
                match lines.next() {
                    Some(l) => {
                        out.push_str(&convert_for(l));
                        out.push('\n');
                        depth += count_braces(l.trim());
                    }
                    None => return Err("unterminated gpu fn body".to_string()),
                }
            }
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_gpu_keyword() {
        let src = "gpu fn f(x: f32) -> f32 { x }\n";
        let out = transpile(src).unwrap();
        assert!(out.contains("fn f(x: f32) -> f32"));
        assert!(!out.contains("gpu fn"));
    }

    #[test]
    fn converts_for_to_iter_mut() {
        let src = "gpu fn f(s: &mut [f32]) -> () {\nfor p in s {\n*p = *p + 1.0;\n}\n}\n";
        let out = transpile(src).unwrap();
        assert!(out.contains("for p in s.iter_mut()"));
    }

    #[test]
    fn injects_runtime_builtins() {
        let out = transpile("fn main() {}\n").unwrap();
        assert!(out.contains("fn sum"));
        assert!(out.contains("fn gaussian_blur"));
        assert!(out.contains("fn fft"));
    }

    #[test]
    fn rejects_unterminated_body() {
        let src = "gpu fn f() {\nlet x = 1;\n";
        assert!(transpile(src).is_err());
    }
}
