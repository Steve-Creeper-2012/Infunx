//! Direct vooda -> SPIR-V 1.6 backend (no WGSL intermediate).
//!
//! The compiler parses vooda bodies into a small structured AST, lowers that
//! directly to SPIR-V SSA instructions with explicit basic blocks, and runs
//! optimization passes on the word stream. No WGSL text is ever produced.
//!
//! Platform-independent: Windows/Vulkan consumes these words directly; macOS
//! converts them to MSL via `gpu::spirv_to_msl`.

use crate::{Kernel, Stage};
use spirv::{AddressingModel, BuiltIn, Capability, Decoration, ExecutionMode,
            ExecutionModel, FunctionControl, GlslStd450Op, MemoryModel, Op, StorageClass};

pub const MAGIC: u32 = 0x0723_0203;
const VERSION: u32 = (1 << 16) | (6 << 8);

// ---------------------------------------------------------------------------
// Structured AST
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Expr {
    Lit(f32),
    Var(String),
    Index(Box<Expr>, Box<Expr>),
    Member(Box<Expr>, String),
    Cast(Box<Expr>, ValTy),
    Call(String, Vec<Expr>),
    Bin(String, Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
}

#[derive(Debug, Clone)]
enum Stmt {
    Let { name: String, expr: Expr, #[allow(dead_code)] mutable: bool },
    Assign { target: String, index: Option<Expr>, expr: Expr },
    If { cond: Expr, body: Vec<Stmt>, else_body: Vec<Stmt> },
    For { var: String, end: Expr, body: Vec<Stmt> },
    Return(Vec<Expr>),
}

fn tokenize(s: &str) -> Vec<String> {
    let mut toks = Vec::new();
    let c: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() { i += 1; continue; }
        if ch.is_ascii_digit() || (ch == '.' && i + 1 < c.len() && c[i + 1].is_ascii_digit()) {
            let mut num = String::new();
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.') { num.push(c[i]); i += 1; }
            // consume numeric type suffix as part of the number, then drop it
            if i < c.len() && (c[i] == 'f' || c[i] == 'u' || c[i] == 'i') {
                let start = i;
                while i < c.len() && (c[i].is_alphanumeric()) { i += 1; }
                let suf: String = c[start..i].iter().collect();
                if !matches!(suf.as_str(), "f32" | "f64" | "u32" | "i32" | "usize") {
                    num.push_str(&suf);
                }
            }
            toks.push(num); continue;
        }
        if "+-*/%(),[]<>=!&|.".contains(ch) {
            // two-char operators: <= >= == != && ||
            let next = c.get(i + 1).copied();
            let two = match (ch, next) {
                ('<', Some('=')) => Some("<="), ('>', Some('=')) => Some(">="),
                ('=', Some('=')) => Some("=="), ('!', Some('=')) => Some("!="),
                ('&', Some('&')) => Some("&&"), ('|', Some('|')) => Some("||"), _ => None,
            };
            if let Some(op) = two { toks.push(op.to_string()); i += 2; continue; }
            toks.push(ch.to_string()); i += 1; continue;
        }
        let mut ident = String::new();
        while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') { ident.push(c[i]); i += 1; }
        if ident.is_empty() { i += 1; continue; } // skip unknown char, never loop forever
        toks.push(ident);
    }
    toks
}
struct P { toks: Vec<String>, pos: usize }
impl P {
    fn peek(&self) -> Option<&str> { self.toks.get(self.pos).map(|s| s.as_str()) }
    fn next(&mut self) -> Option<String> { let t = self.toks.get(self.pos).cloned(); if t.is_some() { self.pos += 1; } t }
    fn eat(&mut self, s: &str) -> bool { if self.peek() == Some(s) { self.pos += 1; true } else { false } }
    fn expr(&mut self) -> Result<Expr, String> { self.cmp() }
    fn cmp(&mut self) -> Result<Expr, String> {
        let mut l = self.add()?;
        loop {
            let op = match self.peek() {
                Some("<") | Some(">") | Some("<=") | Some(">=") | Some("==") | Some("!=") => self.next().unwrap(),
                _ => break,
            };
            let r = self.add()?; l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn add(&mut self) -> Result<Expr, String> {
        let mut l = self.mul()?;
        loop {
            let op = match self.peek() { Some("+") | Some("-") => self.next().unwrap(), _ => break };
            let r = self.mul()?; l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn mul(&mut self) -> Result<Expr, String> {
        let mut l = self.unary()?;
        loop {
            let op = match self.peek() { Some("*") | Some("/") | Some("%") => self.next().unwrap(), _ => break };
            let r = self.unary()?; l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn unary(&mut self) -> Result<Expr, String> {
        if self.eat("-") { return Ok(Expr::Neg(Box::new(self.unary()?))); }
        let mut e = self.postfix()?;
        while self.eat("as") {
            let t = self.next().ok_or("expected type after as")?;
            let ty = match t.as_str() { "f32" | "f64" => ValTy::F32, "u32" | "usize" | "i32" => ValTy::U32, _ => return Err(format!("bad cast type {}", t)) };
            e = Expr::Cast(Box::new(e), ty);
        }
        Ok(e)
    }
    fn postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.primary()?;
        loop {
            if self.eat("[") {
                let idx = self.expr()?;
                if !self.eat("]") { return Err("expected ]".into()); }
                e = Expr::Index(Box::new(e), Box::new(idx));
            } else if self.eat(".") {
                let f = self.next().ok_or("expected member name")?;
                if self.eat("(") {
                    let mut args = Vec::new();
                    while self.peek() != Some(")") {
                        args.push(self.expr()?);
                        if !self.eat(",") { break; }
                    }
                    if !self.eat(")") { return Err("expected ) in method call".into()); }
                    // base becomes first arg
                    let mut all = vec![e.clone()];
                    all.extend(args);
                    e = Expr::Call(f, all);
                } else {
                    e = Expr::Member(Box::new(e), f);
                }
            } else { break; }
        }
        Ok(e)
    }
    fn primary(&mut self) -> Result<Expr, String> {
        let t = self.next().ok_or("unexpected end of expr")?;
        if t == "(" { let e = self.expr()?; if !self.eat(")") { return Err("expected )".into()); } return Ok(e); }
        if t.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
            return Ok(Expr::Lit(t.parse::<f32>().map_err(|e| e.to_string())?));
        }
        if self.peek() == Some("(") {
            self.next();
            let mut args = Vec::new();
            while self.peek() != Some(")") {
                args.push(self.expr()?);
                if !self.eat(",") { break; }
            }
            if !self.eat(")") { return Err("expected ) in call".into()); }
            return Ok(Expr::Call(t, args));
        }
        Ok(Expr::Var(t))
    }
}
fn clean_tokens(s: &str) -> Vec<String> {
    // Drop Rust numeric type suffix tokens (f32/u32/usize/i32/f64) that follow a literal.
    let toks = tokenize(s);
    let mut out = Vec::new();
    for t in toks {
        if matches!(t.as_str(), "f32" | "f64" | "u32" | "i32" | "usize")
            && out.last().map(|p: &String| p.starts_with(|c: char| c.is_ascii_digit() || c == '.')).unwrap_or(false)
        { continue; }
        out.push(t);
    }
    out
}

fn parse_expr(s: &str) -> Result<Expr, String> {
    let mut p = P { toks: clean_tokens(s), pos: 0 };
    let e = p.expr()?;
    if p.pos != p.toks.len() { return Err(format!("trailing in expr: {:?}", &p.toks[p.pos..])); }
    Ok(e)
}

fn strip_suffix<'a>(s: &'a str, suf: &str) -> &'a str { s.strip_suffix(suf).unwrap_or(s) }

/// Parse a return expression: either one expression or a tuple .
fn parse_return_exprs(s: &str) -> Result<Vec<Expr>, String> {
    let t = s.trim();
    if t.starts_with('(') && t.ends_with(')') {
        let inner = &t[1..t.len() - 1];
        // split top-level commas
        let mut parts = Vec::new();
        let mut depth = 0i32;
        let mut start = 0usize;
        for (i, c) in inner.char_indices() {
            match c {
                '(' | '[' => depth += 1,
                ')' | ']' => depth -= 1,
                ',' if depth == 0 => { parts.push(inner[start..i].trim().to_string()); start = i + 1; }
                _ => {}
            }
        }
        parts.push(inner[start..].trim().to_string());
        if parts.len() > 1 {
            let mut out = Vec::new();
            for p in parts { out.push(parse_expr(&p)?); }
            return Ok(out);
        }
    }
    Ok(vec![parse_expr(t)?])
}

/// Split lines so each holds at most one top-level statement.
fn normalize_lines(lines: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for l in lines {
        let replaced = l.replace("} else {", "}\nelse {");
        for part in replaced.split('\n') {
            let mut cur = String::new();
            let mut pdepth = 0i32; // (), []
            let mut bdepth = 0i32; // {}, {} blocks on same line stay intact
            for c in part.chars() {
                match c {
                    '(' | '[' => pdepth += 1,
                    ')' | ']' => pdepth -= 1,
                    '{' => bdepth += 1,
                    '}' => bdepth -= 1,
                    _ => {}
                }
                cur.push(c);
                if c == ';' && pdepth == 0 && bdepth == 0 {
                    if !cur.trim().is_empty() { out.push(cur.trim().to_string()); }
                    cur.clear();
                }
            }
            let tail = cur.trim();
            if !tail.is_empty() { out.push(tail.to_string()); }
        }
    }
    out
}

fn parse_stmts(raw_lines: &[String]) -> Result<Vec<Stmt>, String> {
    let lines = normalize_lines(raw_lines);
    let mut stmts = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let raw = lines[i].trim();
        let t = strip_suffix(strip_suffix(raw, ";"), "{").trim();
        if t.is_empty() || t.starts_with("//") { i += 1; continue; }
        if t.starts_with("let ") || t.starts_with("let mut ") {
            let mutable = t.starts_with("let mut ");
            let rest = &t[if mutable { 8 } else { 4 }..];
            let eq = rest.find('=').ok_or("let without =")?;
            let lhs = rest[..eq].trim();
            let name = lhs.split(':').next().unwrap().trim().to_string();
            let rhs = rest[eq + 1..].trim();
            stmts.push(Stmt::Let { name, expr: parse_expr(rhs)?, mutable });
            i += 1; continue;
        }
        if raw.starts_with("if ") {
            let mut then_body: Vec<Stmt> = Vec::new();
            let mut cond_s = String::new();
            let mut next_i = i + 1;
            let mut matched = false;
            if let Some(brace) = raw.find('{') {
                if raw.ends_with('{') {
                    cond_s = raw[3..raw.len() - 1].trim().to_string();
                    let (body, nx) = collect_block(&lines, i)?;
                    then_body = parse_stmts(&body)?;
                    next_i = nx;
                    matched = true;
                } else if raw.trim_end().ends_with('}') {
                    cond_s = raw[3..brace].trim().to_string();
                    let inner = &raw[brace + 1..raw.trim_end().len() - 1];
                    then_body = parse_stmts(&[inner.trim().to_string()])?;
                    next_i = i + 1;
                    matched = true;
                }
            }
            if !matched { i += 1; continue; }
            let mut else_body: Vec<Stmt> = Vec::new();
            if next_i < lines.len() {
                let nx = lines[next_i].trim();
                if nx == "else {" {
                    let (eb, nn) = collect_block(&lines, next_i)?;
                    else_body = parse_stmts(&eb)?;
                    next_i = nn;
                } else if nx.starts_with("else {") && nx.trim_end().ends_with('}') {
                    let inner = &nx["else {".len()..nx.trim_end().len() - 1];
                    else_body = parse_stmts(&[inner.trim().to_string()])?;
                    next_i += 1;
                } else if nx.starts_with("else if ") {
                    // nested if inside else branch
                    let inner_if = nx[5..].to_string();
                    let mut sub = vec![inner_if];
                    if nx.ends_with('{') {
                        let (eb, nn) = collect_block(&lines, next_i)?;
                        sub.extend(eb);
                        next_i = nn;
                    } else { next_i += 1; }
                    else_body = parse_stmts(&sub)?;
                }
            }
            stmts.push(Stmt::If { cond: parse_expr(&cond_s)?, body: then_body, else_body });
            i = next_i; continue;
        }
        if raw.starts_with("for ") && raw.contains(" in 0..") && raw.ends_with('{') {
            let rest = raw[4..raw.len() - 1].trim();
            let inp = rest.find(" in 0..").ok_or("bad for")?;
            let var = rest[..inp].trim().to_string();
            let end_s = rest[inp + 7..].trim();
            let (body, next) = collect_block(&lines, i)?;
            stmts.push(Stmt::For { var, end: parse_expr(end_s)?, body: parse_stmts(&body)? });
            i = next; continue;
        }
        if raw.starts_with("return ") {
            let s = raw[7..].trim().trim_end_matches(';');
            stmts.push(Stmt::Return(parse_return_exprs(s)?));
            i += 1; continue;
        }
        if let Some(eq) = raw.find('=') {
            if !raw[..eq].contains("==") {
                let lhs = raw[..eq].trim();
                let rhs = raw[eq + 1..].trim().trim_end_matches(';').trim();
                let (target, index) = match lhs.find('[') {
                    Some(b) => {
                        let name = lhs[..b].trim().to_string();
                        let idx = lhs[b + 1..].trim().trim_end_matches(']');
                        (name, Some(parse_expr(idx)?))
                    }
                    None => (lhs.to_string(), None),
                };
                stmts.push(Stmt::Assign { target, index, expr: parse_expr(rhs)? });
                i += 1; continue;
            }
        }
        i += 1;
    }
    Ok(stmts)
}

/// Collect the INNER lines of a block whose opener is at `start`.
/// Returns (inner_lines, index_after_closing_brace).
fn collect_block(lines: &[String], start: usize) -> Result<(Vec<String>, usize), String> {
    // `start` is the opener line ending with '{'; begin at start+1 with depth 0.
    let mut depth = 0i32;
    let mut out = Vec::new();
    let mut i = start + 1;
    while i < lines.len() {
        let line = &lines[i];
        let mut d = 0i32;
        for c in line.chars() { if c == '{' { d += 1; } else if c == '}' { d -= 1; } }
        let before = depth;
        depth += d;
        if depth < 0 { return Ok((out, i + 1)); } // closing brace line
        out.push(line.clone());
        let _ = before;
        i += 1;
    }
    Err("unterminated block".into())
}

// ---------------------------------------------------------------------------
// SPIR-V value types & builder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValTy { F32, U32, Bool, Vec2, Vec3, Vec4 }

#[derive(Clone)]
struct Var { ptr: u32, ty: ValTy, #[allow(dead_code)] is_output: bool, member: Option<u32> }

struct Builder {
    header: Vec<u32>, ann: Vec<u32>, types: Vec<u32>, funcs: Vec<u32>,
    next_id: u32, block: Vec<u32>,
    t_void: u32, t_float: u32, t_uint: u32, t_bool: u32,
    t_vec: [u32; 5], // index 2..4
    std450: u32,
    syms: std::collections::BTreeMap<String, Var>,
    const_f32: std::collections::BTreeMap<u32, f32>,
    out_vars: Vec<u32>, // pointer ids of shader output variables (vertex: position[, color]; fragment: location 0)
}

impl Builder {
    fn new() -> Self {
        let mut b = Builder {
            header: Vec::new(), ann: Vec::new(), types: Vec::new(), funcs: Vec::new(),
            next_id: 1, block: Vec::new(), t_void: 0, t_float: 0, t_uint: 0, t_bool: 0,
            t_vec: [0; 5], std450: 0, syms: Default::default(),
            const_f32: Default::default(), out_vars: Vec::new(),
        };
        Self::emit_word(&mut b.header, Op::Capability, &[Capability::Shader as u32]);
        b.std450 = b.id();
        let mut imp = vec![b.std450]; imp.extend(string_words("GLSL.std.450")); Self::emit_word(&mut b.header, Op::ExtInstImport, &imp);
        Self::emit_word(&mut b.header, Op::MemoryModel, &[AddressingModel::Logical as u32, MemoryModel::GLSL450 as u32]);
        b.t_void = b.type_simple(Op::TypeVoid, &[]);
        b.t_float = b.type_simple(Op::TypeFloat, &[32]);
        b.t_uint = b.type_simple(Op::TypeInt, &[32, 0]);
        b.t_bool = b.type_simple(Op::TypeBool, &[]);
        for n in 2..=4 { b.t_vec[n] = b.type_simple(Op::TypeVector, &[b.t_float, n as u32]); }
        b
    }
    fn id(&mut self) -> u32 { let i = self.next_id; self.next_id += 1; i }
    fn emit_word(dst: &mut Vec<u32>, op: Op, ops: &[u32]) {
        dst.push(((ops.len() as u32 + 1) << 16) | op as u32);
        dst.extend_from_slice(ops);
    }
    fn inst(&mut self, op: Op, result_ty: Option<u32>, ops: &[u32]) -> u32 {
        let id = self.id();
        let mut all = Vec::new();
        if let Some(t) = result_ty { all.push(t); }
        all.push(id);
        all.extend_from_slice(ops);
        Self::emit_word(&mut self.block, op, &all);
        id
    }
    fn type_simple(&mut self, op: Op, ops: &[u32]) -> u32 {
        let id = self.id(); let mut all = vec![id]; all.extend_from_slice(ops);
        Self::emit_word(&mut self.types, op, &all); id
    }
    fn ty_id(&self, t: ValTy) -> u32 {
        match t { ValTy::F32 => self.t_float, ValTy::U32 => self.t_uint, ValTy::Bool => self.t_bool,
                  ValTy::Vec2 => self.t_vec[2], ValTy::Vec3 => self.t_vec[3], ValTy::Vec4 => self.t_vec[4] }
    }
    fn const_f32(&mut self, v: f32) -> u32 {
        let id = self.id();
        Self::emit_word(&mut self.types, Op::Constant, &[self.t_float, id, v.to_bits()]);
        self.const_f32.insert(id, v);
        id
    }
    fn const_u32(&mut self, v: u32) -> u32 {
        let id = self.id(); Self::emit_word(&mut self.types, Op::Constant, &[self.t_uint, id, v]); id
    }
    fn decorate(&mut self, target: u32, dec: Decoration, extra: &[u32]) {
        let mut ops = vec![target, dec as u32]; ops.extend_from_slice(extra);
        Self::emit_word(&mut self.ann, Op::Decorate, &ops);
    }
    fn ptr_type(&mut self, sc: StorageClass, pointee: u32) -> u32 {
        self.type_simple(Op::TypePointer, &[sc as u32, pointee])
    }
    fn seg(&mut self) -> Vec<u32> { std::mem::take(&mut self.block) }
    fn ext(&mut self, op: GlslStd450Op, ty: ValTy, args: &[u32]) -> u32 {
        // OpExtInst: [ResultType, ResultId, Set, Instruction, Operands...]
        let mut ops = vec![self.std450, op as u32];
        ops.extend_from_slice(args);
        self.inst(Op::ExtInst, Some(self.ty_id(ty)), &ops)
    }
    fn load(&mut self, var: &Var) -> u32 {
        let ptr = if let Some(m) = var.member {
            let sc = StorageClass::Uniform;
            let pty = self.ptr_type(sc, self.t_uint);
            let mid = self.const_u32(m);
            self.inst(Op::AccessChain, Some(pty), &[var.ptr, mid])
        } else { var.ptr };
        self.inst(Op::Load, Some(self.ty_id(var.ty)), &[ptr])
    }
    fn store(&mut self, var: &Var, val: u32) {
        Self::emit_word(&mut self.block, Op::Store, &[var.ptr, val]);
    }
    fn bin(&mut self, op: &str, a: (u32, ValTy), b: (u32, ValTy)) -> Result<(u32, ValTy), String> {
        let ty = a.1;
        let sop = match op {
            "+" => if a.1 == ValTy::U32 { Op::IAdd } else { Op::FAdd },
            "-" => if a.1 == ValTy::U32 { Op::ISub } else { Op::FSub },
            "*" => if a.1 == ValTy::U32 { Op::IMul } else { Op::FMul },
            "/" => if a.1 == ValTy::U32 { Op::UDiv } else { Op::FDiv },
            "%" => if a.1 == ValTy::U32 { Op::UMod } else { Op::FMod },
            _ => return Err(format!("unknown binop {}", op)),
        };
        let id = self.inst(sop, Some(self.ty_id(ty)), &[a.0, b.0]);
        Ok((id, ty))
    }
    fn eval(&mut self, e: &Expr) -> Result<(u32, ValTy), String> {
        match e {
            Expr::Lit(v) => Ok((self.const_f32(*v), ValTy::F32)),
            Expr::Var(n) => {
                let var = self.syms.get(n).cloned().ok_or_else(|| format!("unknown var {}", n))?;
                Ok((self.load(&var), var.ty))
            }
            Expr::Neg(x) => {
                let (v, t) = self.eval(x)?;
                let id = self.inst(Op::FNegate, Some(self.ty_id(t)), &[v]);
                Ok((id, t))
            }
            Expr::Bin(op, l, r) => {
                // Constant folding at AST level (safe: no instructions emitted).
                if let (Expr::Lit(a), Expr::Lit(b)) = (l.as_ref(), r.as_ref()) {
                    let v = match op.as_str() { "+" => a + b, "-" => a - b, "*" => a * b, "/" => a / b, "%" => a % b, _ => f32::NAN };
                    if !v.is_nan() { return Ok((self.const_f32(v), ValTy::F32)); }
                }
                // Neg(Lit) folding
                let a = self.eval(l)?; let b = self.eval(r)?;
                // Unify u32 op int-literal (e.g. vertex_id * 3) -> both u32.
                let (a, b) = if a.1 == ValTy::U32 && b.1 == ValTy::F32 {
                    if let Expr::Lit(v) = r.as_ref() { (a, (self.const_u32(*v as u32), ValTy::U32)) } else { (a, b) }
                } else if a.1 == ValTy::F32 && b.1 == ValTy::U32 {
                    if let Expr::Lit(v) = l.as_ref() { ((self.const_u32(*v as u32), ValTy::U32), b) } else { (a, b) }
                } else { (a, b) };
                // Comparison operators -> bool result.
                if matches!(op.as_str(), "<" | ">" | "<=" | ">=" | "==" | "!=") {
                    let (cop, use_uint) = match (op.as_str(), a.1 == ValTy::U32) {
                        ("<", true) => (Op::ULessThan, true), ("<", false) => (Op::FOrdLessThan, false),
                        (">", true) => (Op::UGreaterThan, true), (">", false) => (Op::FOrdGreaterThan, false),
                        ("<=", true) => (Op::ULessThanEqual, true), ("<=", false) => (Op::FOrdLessThanEqual, false),
                        (">=", true) => (Op::UGreaterThanEqual, true), (">=", false) => (Op::FOrdGreaterThanEqual, false),
                        ("==", true) => (Op::IEqual, true), ("==", false) => (Op::FOrdEqual, false),
                        ("!=", true) => (Op::INotEqual, true), ("!=", false) => (Op::FOrdNotEqual, false),
                        _ => unreachable!(),
                    };
                    let _ = use_uint;
                    let id = self.inst(cop, Some(self.t_bool), &[a.0, b.0]);
                    return Ok((id, ValTy::Bool));
                }
                if a.1 == ValTy::F32 && b.1 == ValTy::F32 && op == "%" {
                    return Ok((self.inst(Op::FMod, Some(self.t_float), &[a.0, b.0]), ValTy::F32));
                }
                self.bin(op, a, b)
            }
            Expr::Index(base, idx) => {
                let (bidx, ity) = self.eval(idx)?;
                let bidx = if ity == ValTy::U32 { bidx }
                    else if let Expr::Lit(v) = idx.as_ref() { self.const_u32(*v as u32) }
                    else { return Err("index must be integer".into()); };
                let ptr_id = match base.as_ref() {
                    Expr::Var(n) => self.syms.get(n).cloned().ok_or("unknown base")?.ptr,
                    _ => return Err("complex index base".into()),
                };
                // base is a storage struct with a runtime array member 0; access chain [0, index]
                let zero = self.const_u32(0);
                let epty = self.ptr_type(StorageClass::StorageBuffer, self.t_float);
                let elem_ptr = self.inst(Op::AccessChain, Some(epty), &[ptr_id, zero, bidx]);
                let val = self.inst(Op::Load, Some(self.t_float), &[elem_ptr]);
                Ok((val, ValTy::F32))
            }
            Expr::Cast(inner, ty) => {
                let (v, from) = self.eval(inner)?;
                if from == *ty { return Ok((v, *ty)); }
                let id = if *ty == ValTy::F32 { self.inst(Op::ConvertUToF, Some(self.t_float), &[v]) }
                         else { self.inst(Op::ConvertFToU, Some(self.t_uint), &[v]) };
                Ok((id, *ty))
            }
            Expr::Member(base, field) => {
                let (b, _) = self.eval(base)?;
                let idx = match field.as_str() {
                    "x" => 0u32, "y" => 1, "z" => 2, "w" => 3,
                    _ => return Err(format!("unknown member {}", field)),
                };
                let id = self.inst(Op::CompositeExtract, Some(self.t_float), &[b, idx]);
                Ok((id, ValTy::F32))
            }
            Expr::Call(name, args) => {
                if name == "transform" { return self.eval_transform(args); }
                if name == "trace_sphere" { return self.eval_trace_sphere(args); }
                let mut vals = Vec::new();
                for a in args { vals.push(self.eval(a)?); }
                match name.as_str() {
                    "thread_idx" | "block_idx" | "block_dim" => {
                        let key = match name.as_str() { "thread_idx" => "tid", "block_idx" => "bid", _ => "bdim" };
                        let v = self.syms.get(key).cloned().ok_or_else(|| format!("{} outside compute", name))?;
                        Ok((self.load(&v), ValTy::U32))
                    }
                    "vec2" | "vec3" | "vec4" => {
                        let n = name[3..].parse::<usize>().unwrap();
                        
                        let ty = match n { 2 => ValTy::Vec2, 3 => ValTy::Vec3, 4 => ValTy::Vec4, _ => unreachable!() };
                        let ids: Vec<u32> = vals.iter().map(|v| v.0).collect();
                        let id = self.inst(Op::CompositeConstruct, Some(self.ty_id(ty)), &ids);
                        Ok((id, ty))
                    }
                    "sqrt" => Ok((self.ext(GlslStd450Op::Sqrt, ValTy::F32, &[vals[0].0]), ValTy::F32)),
                    "abs" => Ok((self.ext(GlslStd450Op::FAbs, ValTy::F32, &[vals[0].0]), ValTy::F32)),
                    "min" => Ok((self.ext(GlslStd450Op::FMin, ValTy::F32, &[vals[0].0, vals[1].0]), ValTy::F32)),
                    "max" => Ok((self.ext(GlslStd450Op::FMax, ValTy::F32, &[vals[0].0, vals[1].0]), ValTy::F32)),
                    "dot" => Ok((self.inst(Op::Dot, Some(self.t_float), &[vals[0].0, vals[1].0]), ValTy::F32)),
                    "cross" => Ok((self.ext(GlslStd450Op::Cross, ValTy::Vec3, &[vals[0].0, vals[1].0]), ValTy::Vec3)),
                    "normalize" => Ok((self.ext(GlslStd450Op::Normalize, vals[0].1, &[vals[0].0]), vals[0].1)),
                    "length" => Ok((self.ext(GlslStd450Op::Length, ValTy::F32, &[vals[0].0]), ValTy::F32)),
                    "distance" => Ok((self.ext(GlslStd450Op::Distance, ValTy::F32, &[vals[0].0, vals[1].0]), ValTy::F32)),
                    "reflect" => Ok((self.ext(GlslStd450Op::Reflect, vals[0].1, &[vals[0].0, vals[1].0]), vals[0].1)),
                    "refract" => Ok((self.ext(GlslStd450Op::Refract, vals[0].1, &[vals[0].0, vals[1].0, vals[2].0]), vals[0].1)),
                    "lerp" | "mix" => Ok((self.ext(GlslStd450Op::FMix, vals[0].1, &[vals[0].0, vals[1].0, vals[2].0]), vals[0].1)),
                    _ => Err(format!("unknown builtin {}", name)),
                }
            }
        }
    }
    /// `transform(mat4_buffer, vec4)` -> 4x4 matrix-vector product (column-major).
    /// The matrix comes from a 16-float storage buffer (cross-platform, no matrix ops).
    /// `trace_sphere(ro: vec3, rd: vec3, cx, cy, cz, r)` -> hit distance t, or -1.0 if missed.
    fn eval_trace_sphere(&mut self, args: &[Expr]) -> Result<(u32, ValTy), String> {
        if args.len() != 6 { return Err("trace_sphere expects (ro, rd, cx, cy, cz, r)".into()); }
        let (rov, _) = self.eval(&args[0])?;
        let (rdv, _) = self.eval(&args[1])?;
        let cx = self.eval(&args[2])?.0; let cy = self.eval(&args[3])?.0; let cz = self.eval(&args[4])?.0;
        let r = self.eval(&args[5])?.0;
        // c = vec3(cx, cy, cz)
        let cv = self.inst(Op::CompositeConstruct, Some(self.t_vec[3]), &[cx, cy, cz]);
        // oc = ro - c (vector subtract)
        let oc = self.inst(Op::FSub, Some(self.t_vec[3]), &[rov, cv]);
        // b = dot(oc, rd)
        let b = self.inst(Op::Dot, Some(self.t_float), &[oc, rdv]);
        // cterm = dot(oc, oc) - r*r
        let doc = self.inst(Op::Dot, Some(self.t_float), &[oc, oc]);
        let rr = self.inst(Op::FMul, Some(self.t_float), &[r, r]);
        let cterm = self.inst(Op::FSub, Some(self.t_float), &[doc, rr]);
        // disc = b*b - cterm
        let bb = self.inst(Op::FMul, Some(self.t_float), &[b, b]);
        let disc = self.inst(Op::FSub, Some(self.t_float), &[bb, cterm]);
        // t = -b - sqrt(max(disc, 0))
        let zero_f = self.const_f32(0.0);
        let disc_pos = self.ext(GlslStd450Op::FMax, ValTy::F32, &[disc, zero_f]);
        let sq = self.ext(GlslStd450Op::Sqrt, ValTy::F32, &[disc_pos]);
        let nb = self.inst(Op::FNegate, Some(self.t_float), &[b]);
        let t = self.inst(Op::FSub, Some(self.t_float), &[nb, sq]);
        // select(disc > 0, t, -1.0)
        let cond = self.inst(Op::FOrdGreaterThan, Some(self.t_bool), &[disc, zero_f]);
        let minus_one = self.const_f32(-1.0);
        let sel = self.inst(Op::Select, Some(self.t_float), &[cond, t, minus_one]);
        Ok((sel, ValTy::F32))
    }
    fn eval_transform(&mut self, args: &[Expr]) -> Result<(u32, ValTy), String> {
        if args.len() != 2 { return Err("transform(mat, vec) needs 2 args".into()); }
        let mname = match &args[0] {
            Expr::Var(n) => n.clone(),
            _ => return Err("transform: first arg must be a buffer name".into()),
        };
        let mvar = self.syms.get(&mname).cloned().ok_or("unknown matrix buffer")?;
        let (pv, pty) = self.eval(&args[1])?;
        if pty != ValTy::Vec4 { return Err("transform: second arg must be vec4".into()); }
        let px = self.inst(Op::CompositeExtract, Some(self.t_float), &[pv, 0]);
        let py = self.inst(Op::CompositeExtract, Some(self.t_float), &[pv, 1]);
        let pz = self.inst(Op::CompositeExtract, Some(self.t_float), &[pv, 2]);
        let pw = self.inst(Op::CompositeExtract, Some(self.t_float), &[pv, 3]);
        let zero = self.const_u32(0);
        let epty = self.ptr_type(StorageClass::StorageBuffer, self.t_float);
        let mut m = [0u32; 16];
        for i in 0..16 {
            let idx = self.const_u32(i as u32);
            let p = self.inst(Op::AccessChain, Some(epty), &[mvar.ptr, zero, idx]);
            m[i] = self.inst(Op::Load, Some(self.t_float), &[p]);
        }
        // column-major: out[r] = m[r]*px + m[4+r]*py + m[8+r]*pz + m[12+r]*pw
        let mut out = [0u32; 4];
        for r in 0..4 {
            let a = self.inst(Op::FMul, Some(self.t_float), &[m[r], px]);
            let b = self.inst(Op::FMul, Some(self.t_float), &[m[4 + r], py]);
            let c = self.inst(Op::FMul, Some(self.t_float), &[m[8 + r], pz]);
            let d = self.inst(Op::FMul, Some(self.t_float), &[m[12 + r], pw]);
            let ab = self.inst(Op::FAdd, Some(self.t_float), &[a, b]);
            let cd = self.inst(Op::FAdd, Some(self.t_float), &[c, d]);
            out[r] = self.inst(Op::FAdd, Some(self.t_float), &[ab, cd]);
        }
        let v = self.inst(Op::CompositeConstruct, Some(self.t_vec[4]), &out);
        Ok((v, ValTy::Vec4))
    }
    fn lower_stmts(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        for s in stmts {
            match s {
                Stmt::Let { name, expr, .. } => {
                    let (v, ty) = self.eval(expr)?;
                    let pty = self.ptr_type(StorageClass::Function, self.ty_id(ty));
                    let ptr = self.inst(Op::Variable, Some(pty), &[StorageClass::Function as u32]);
                    Self::emit_word(&mut self.block, Op::Store, &[ptr, v]);
                    self.syms.insert(name.clone(), Var { ptr, ty, is_output: false, member: None });
                }
                Stmt::Assign { target, index, expr } => {
                    let (v, _) = self.eval(expr)?;
                    if let Some(idx) = index {
                        let (bidx, ity) = self.eval(idx)?;
                        let bidx = if ity == ValTy::U32 { bidx }
                            else if let Expr::Lit(v) = idx { self.const_u32(*v as u32) }
                            else { return Err("index must be integer".into()); };
                        let var = self.syms.get(target).cloned().ok_or_else(|| format!("unknown target: {}", target))?;
                        let zero = self.const_u32(0);
                        let epty = self.ptr_type(StorageClass::StorageBuffer, self.t_float);
                        let elem_ptr = self.inst(Op::AccessChain, Some(epty), &[var.ptr, zero, bidx]);
                        Self::emit_word(&mut self.block, Op::Store, &[elem_ptr, v]);
                    } else {
                        let var = self.syms.get(target).cloned().ok_or_else(|| format!("unknown target: {}", target))?;
                        self.store(&var, v);
                    }
                }
                Stmt::If { cond, body, else_body } => {
                    let (c, cty) = self.eval(cond)?;
                    // cond is bool when it came from a comparison; otherwise compare != 0.
                    let cond_bool = if cty == ValTy::Bool { c } else if cty == ValTy::U32 {
                        let zero = self.const_u32(0);
                        self.inst(Op::INotEqual, Some(self.t_bool), &[c, zero])
                    } else {
                        let zero = self.const_f32(0.0);
                        self.inst(Op::FOrdNotEqual, Some(self.t_bool), &[c, zero])
                    };
                    let then_lbl = self.id(); let merge_lbl = self.id(); let else_lbl = self.id();
                    Self::emit_word(&mut self.block, Op::SelectionMerge, &[merge_lbl, 0]);
                    Self::emit_word(&mut self.block, Op::BranchConditional, &[cond_bool, then_lbl, else_lbl]);
                    let seg = self.seg(); self.funcs.extend(seg);
                    Self::emit_word(&mut self.funcs, Op::Label, &[then_lbl]);
                    self.lower_stmts(body)?;
                    Self::emit_word(&mut self.block, Op::Branch, &[merge_lbl]);
                    let seg = self.seg(); self.funcs.extend(seg);
                    Self::emit_word(&mut self.funcs, Op::Label, &[else_lbl]);
                    if !else_body.is_empty() { self.lower_stmts(else_body)?; }
                    Self::emit_word(&mut self.block, Op::Branch, &[merge_lbl]);
                    let seg = self.seg(); self.funcs.extend(seg);
                    Self::emit_word(&mut self.funcs, Op::Label, &[merge_lbl]);
                }
                Stmt::For { var, end, body } => {
                    let (end_v, _) = self.eval(end)?;
                    let zero = self.const_u32(0);
                    let one = self.const_u32(1);
                    let cpty = self.ptr_type(StorageClass::Function, self.t_uint);
                    let cvar = self.inst(Op::Variable, Some(cpty), &[StorageClass::Function as u32]);
                    Self::emit_word(&mut self.block, Op::Store, &[cvar, zero]);
                    self.syms.insert(var.clone(), Var { ptr: cvar, ty: ValTy::U32, is_output: false, member: None });
                    let header = self.id(); let body_lbl = self.id(); let cont = self.id(); let merge = self.id();
                    Self::emit_word(&mut self.block, Op::Branch, &[header]);
                    let seg = self.seg(); self.funcs.extend(seg);
                    Self::emit_word(&mut self.funcs, Op::Label, &[header]);
                    let cur = self.inst(Op::Load, Some(self.t_uint), &[cvar]);
                    // convert end (f32 or u32) to u32 for comparison
                    let end_u = if end_v == 0 { zero } else { end_v };
                    let cond = self.inst(Op::ULessThan, Some(self.t_bool), &[cur, end_u]);
                    Self::emit_word(&mut self.block, Op::LoopMerge, &[merge, cont, 0]);
                    Self::emit_word(&mut self.block, Op::BranchConditional, &[cond, body_lbl, merge]);
                    let seg = self.seg(); self.funcs.extend(seg);
                    Self::emit_word(&mut self.funcs, Op::Label, &[body_lbl]);
                    self.lower_stmts(body)?;
                    Self::emit_word(&mut self.block, Op::Branch, &[cont]);
                    let seg = self.seg(); self.funcs.extend(seg);
                    Self::emit_word(&mut self.funcs, Op::Label, &[cont]);
                    let cur2 = self.inst(Op::Load, Some(self.t_uint), &[cvar]);
                    let next = self.inst(Op::IAdd, Some(self.t_uint), &[cur2, one]);
                    Self::emit_word(&mut self.block, Op::Store, &[cvar, next]);
                    Self::emit_word(&mut self.block, Op::Branch, &[header]);
                    let seg = self.seg(); self.funcs.extend(seg);
                    Self::emit_word(&mut self.funcs, Op::Label, &[merge]);
                }
                Stmt::Return(exprs) => {
                    if self.out_vars.is_empty() {
                        let (v, _) = self.eval(&exprs[0])?;
                        Self::emit_word(&mut self.block, Op::ReturnValue, &[v]);
                    } else {
                        for (i, e) in exprs.iter().enumerate() {
                            let (v, _) = self.eval(e)?;
                            if let Some(&ptr) = self.out_vars.get(i) {
                                Self::emit_word(&mut self.block, Op::Store, &[ptr, v]);
                            }
                        }
                        Self::emit_word(&mut self.block, Op::Return, &[]);
                    }
                    let seg = self.seg(); self.funcs.extend(seg);
                }
            }
        }
        Ok(())
    }
}

fn string_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0); // SPIR-V requires NUL termination
    while b.len() % 4 != 0 { b.push(0); }
    b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Compile a vooda kernel directly into SPIR-V 1.6 words.
pub fn compile(k: &Kernel) -> Result<Vec<u32>, String> {
    if !matches!(k.stage, Stage::Compute | Stage::RayGen | Stage::Vertex | Stage::Fragment) {
        return Err(format!("{} '{}': no direct SPIR-V lowering yet", k.stage.keyword(), k.name));
    }
    let mut b = Builder::new();
    let entry_id = b.id();

    // Storage buffers for slice params.
    let rt_array = b.type_simple(Op::TypeRuntimeArray, &[b.t_float]);
    b.decorate(rt_array, Decoration::ArrayStride, &[4]);
    let mut binding = 0u32;
    let mut scalar_names = Vec::new();
    for p in &k.params {
        if p.is_slice {
            let st = b.type_simple(Op::TypeStruct, &[rt_array]);
            b.decorate(st, Decoration::Block, &[]);
            Builder::emit_word(&mut b.ann, Op::MemberDecorate, &[st, 0, Decoration::Offset as u32, 0]);
            let ptr = b.ptr_type(StorageClass::StorageBuffer, st);
            let vid = b.id();
            Builder::emit_word(&mut b.types, Op::Variable, &[ptr, vid, StorageClass::StorageBuffer as u32]);
            b.decorate(vid, Decoration::DescriptorSet, &[0]);
            b.decorate(vid, Decoration::Binding, &[binding]);
            b.syms.insert(p.name.clone(), Var { ptr: vid, ty: ValTy::F32, is_output: p.is_output, member: None });
            binding += 1;
        } else {
            scalar_names.push(p.name.clone());
        }
    }
    // Uniform struct of u32 scalar params (compute).
    if matches!(k.stage, Stage::Compute | Stage::RayGen) && !scalar_names.is_empty() {
        let members: Vec<u32> = vec![b.t_uint; scalar_names.len()];
        let st = b.type_simple(Op::TypeStruct, &members);
        b.decorate(st, Decoration::Block, &[]);
        for i in 0..scalar_names.len() { Builder::emit_word(&mut b.ann, Op::MemberDecorate, &[st, i as u32, Decoration::Offset as u32, (i * 4) as u32]); }
        let ptr = b.ptr_type(StorageClass::Uniform, st);
        let vid = b.id();
        Builder::emit_word(&mut b.types, Op::Variable, &[ptr, vid, StorageClass::Uniform as u32]);
        b.decorate(vid, Decoration::DescriptorSet, &[0]);
        b.decorate(vid, Decoration::Binding, &[binding]);
        // Map each scalar name to (uniform ptr, member index)
        for (i, name) in scalar_names.iter().enumerate() {
            b.syms.insert(name.clone(), Var { ptr: vid, ty: ValTy::U32, is_output: false, member: Some(i as u32) });
            let _ = i; // TODO member access
        }
        let _ = binding;
    }

    // Builtin inputs / outputs.
    let mut entry_params: Vec<u32> = Vec::new();
    match k.stage {
        Stage::Compute | Stage::RayGen => {
            let gid_ty = b.type_simple(Op::TypeVector, &[b.t_uint, 3]);
            let ptr = b.ptr_type(StorageClass::Input, gid_ty);
            let vid = b.id();
            Builder::emit_word(&mut b.types, Op::Variable, &[ptr, vid, StorageClass::Input as u32]);
            b.decorate(vid, Decoration::BuiltIn, &[BuiltIn::GlobalInvocationId as u32]);
            b.syms.insert("__gid".into(), Var { ptr: vid, ty: ValTy::Vec3, is_output: false, member: None });
            entry_params.push(vid);
        }
        Stage::Vertex => {
            let ptr = b.ptr_type(StorageClass::Input, b.t_uint);
            let vid = b.id();
            Builder::emit_word(&mut b.types, Op::Variable, &[ptr, vid, StorageClass::Input as u32]);
            b.decorate(vid, Decoration::BuiltIn, &[BuiltIn::VertexIndex as u32]);
            b.syms.insert("vertex_id".into(), Var { ptr: vid, ty: ValTy::U32, is_output: false, member: None });
            entry_params.push(vid);
            // Other non-slice params (e.g. position: vec3) become @location inputs.
            let mut loc = 0u32;
            for p in &k.params {
                if p.is_slice || p.name == "vertex_id" { continue; }
                let ty = match p.ty.trim() {
                    "vec2" => ValTy::Vec2, "vec3" => ValTy::Vec3, "vec4" => ValTy::Vec4,
                    "u32" | "usize" => ValTy::U32, _ => ValTy::F32,
                };
                let pty = b.ptr_type(StorageClass::Input, b.ty_id(ty));
                let vid2 = b.id();
                Builder::emit_word(&mut b.types, Op::Variable, &[pty, vid2, StorageClass::Input as u32]);
                b.decorate(vid2, Decoration::Location, &[loc]);
                b.syms.insert(p.name.clone(), Var { ptr: vid2, ty, is_output: false, member: None });
                entry_params.push(vid2);
                loc += 1;
            }
            // Output: @builtin(position) vec4<f32>
            let out_ptr = b.ptr_type(StorageClass::Output, b.t_vec[4]);
            let out_id = b.id();
            Builder::emit_word(&mut b.types, Op::Variable, &[out_ptr, out_id, StorageClass::Output as u32]);
            b.decorate(out_id, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
            b.out_vars.push(out_id);
            entry_params.push(out_id);
            // Tuple return `(vec4, vec4)` -> second output is a @location(0) color varying.
            if k.ret.contains(',') {
                let col_ptr = b.ptr_type(StorageClass::Output, b.t_vec[4]);
                let col_id = b.id();
                Builder::emit_word(&mut b.types, Op::Variable, &[col_ptr, col_id, StorageClass::Output as u32]);
                b.decorate(col_id, Decoration::Location, &[0]);
                b.out_vars.push(col_id);
                entry_params.push(col_id);
            }
        }
        Stage::Fragment => {
            // Non-slice params (e.g. color: vec4) become @location inputs.
            let mut loc = 0u32;
            for p in &k.params {
                if p.is_slice { continue; }
                let ty = match p.ty.trim() {
                    "vec2" => ValTy::Vec2, "vec3" => ValTy::Vec3, "vec4" => ValTy::Vec4,
                    "u32" | "usize" => ValTy::U32, _ => ValTy::F32,
                };
                let pty = b.ptr_type(StorageClass::Input, b.ty_id(ty));
                let vid = b.id();
                Builder::emit_word(&mut b.types, Op::Variable, &[pty, vid, StorageClass::Input as u32]);
                b.decorate(vid, Decoration::Location, &[loc]);
                b.syms.insert(p.name.clone(), Var { ptr: vid, ty, is_output: false, member: None });
                entry_params.push(vid);
                loc += 1;
            }
            // Output: @location(0) vec4<f32>
            let out_ptr = b.ptr_type(StorageClass::Output, b.t_vec[4]);
            let out_id = b.id();
            Builder::emit_word(&mut b.types, Op::Variable, &[out_ptr, out_id, StorageClass::Output as u32]);
            b.decorate(out_id, Decoration::Location, &[0]);
            b.out_vars.push(out_id);
            entry_params.push(out_id);
        }
        _ => unreachable!(),
    }
    let exec = match k.stage {
        Stage::Compute | Stage::RayGen => ExecutionModel::GLCompute,
        Stage::Vertex => ExecutionModel::Vertex,
        Stage::Fragment => ExecutionModel::Fragment,
        _ => unreachable!(),
    };
    let mut ep_ops = vec![exec as u32, entry_id]; ep_ops.extend(string_words(&k.name)); ep_ops.extend_from_slice(&entry_params);
    Builder::emit_word(&mut b.header, Op::EntryPoint, &ep_ops);
    if matches!(k.stage, Stage::Compute | Stage::RayGen) {
        Builder::emit_word(&mut b.header, Op::ExecutionMode, &[entry_id, ExecutionMode::LocalSize as u32, 64, 1, 1]);
    }

    // Function header + entry block.
    let void_fn_ty = b.type_simple(Op::TypeFunction, &[b.t_void]);
    Builder::emit_word(&mut b.funcs, Op::Function, &[b.t_void, entry_id, FunctionControl::empty().bits(), void_fn_ty]);
    let entry_lbl = b.id();
    Builder::emit_word(&mut b.funcs, Op::Label, &[entry_lbl]);
    let seg = b.seg(); b.funcs.extend(seg);

    // Compute thread id locals from builtins.
    if matches!(k.stage, Stage::Compute | Stage::RayGen) {
        // gid.x / 64 -> bid, gid.x % 64 -> tid, bdim = 64
        let gid_var = b.syms.get("__gid").unwrap().clone();
        let gid = b.load(&gid_var);
        let x = b.inst(Op::CompositeExtract, Some(b.t_uint), &[gid, 0]); // literal index 0
        let c64 = b.const_u32(64);
        let bid = b.inst(Op::UDiv, Some(b.t_uint), &[x, c64]);
        let tid = b.inst(Op::UMod, Some(b.t_uint), &[x, c64]);
        for (name, val) in [("bid", bid), ("tid", tid), ("bdim", c64)] {
            let pty = b.ptr_type(StorageClass::Function, b.t_uint);
            let ptr = b.inst(Op::Variable, Some(pty), &[StorageClass::Function as u32]);
            Builder::emit_word(&mut b.block, Op::Store, &[ptr, val]);
            b.syms.insert(name.into(), Var { ptr, ty: ValTy::U32, is_output: false, member: None });
        }
    }

    // Lower body.
    let body_lines: Vec<String> = k.body.iter().take(k.body.len().saturating_sub(1)).cloned().collect();
    let stmts = parse_stmts(&body_lines)?;
    b.lower_stmts(&stmts)?;

    // Return: ensure the function ends with a terminator.
    if !b.block.is_empty() {
        Builder::emit_word(&mut b.block, Op::Return, &[]);
        let seg = b.seg(); b.funcs.extend(seg);
    } else {
        // block empty means the last emitted instruction (Label/ReturnValue) went straight to funcs.
        let last_op = last_instruction_op(&b.funcs);
        if !matches!(last_op, x if x == Op::Return as u32 || x == Op::ReturnValue as u32 || x == Op::Unreachable as u32) {
            Builder::emit_word(&mut b.funcs, Op::Return, &[]);
        }
    }
    Builder::emit_word(&mut b.funcs, Op::FunctionEnd, &[]);

    let mut out = vec![MAGIC, VERSION, 0, b.next_id, 0];
    out.extend_from_slice(&b.header);
    out.extend_from_slice(&b.ann);
    out.extend_from_slice(&b.types);
    out.extend_from_slice(&b.funcs);
    Ok(out)
}

/// Find the opcode of the last instruction in a word stream.
fn last_instruction_op(words: &[u32]) -> u32 {
    let mut i = 0usize;
    let mut last = 0u32;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() { break; }
        last = words[i] & 0xffff;
        i += wc;
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_kernels;

    fn check_valid(src: &str) -> Vec<u32> {
        let (ks, _) = parse_kernels(src).unwrap();
        let words = compile(&ks[0]).unwrap();
        assert_eq!(words[0], MAGIC);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let m = naga::front::spv::parse_u8_slice(&bytes, &naga::front::spv::Options::default())
            .unwrap_or_else(|e| panic!("naga rejected our SPIR-V: {:?}\nwords={:?}", e, words));
        let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
        v.validate(&m).unwrap_or_else(|e| panic!("validation failed: {:?}", e));
        
        words
    }

    #[test]
    fn matmul_direct_spirv() {
        check_valid(r#"
gpu fn matmul(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    let i = block_idx() * block_dim() + thread_idx();
    let row = i / n;
    let col = i % n;
    let mut acc = 0.0f32;
    for k in 0..n {
        acc = acc + a[row * n + k] * b[k * n + col];
    }
    c[i] = acc;
}
"#);
    }
}
