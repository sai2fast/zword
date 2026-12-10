//! Strict rendering of the representable subset of TIL type expressions.

use super::ordinal::Index;

const MAX_DEPTH: usize = 32;
const MAX_NODES: usize = 256;
const MAX_OUTPUT: usize = 4096;

pub(super) fn identifier(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 256
        && name
            .bytes()
            .enumerate()
            .all(|(i, b)| b == b'_' || b.is_ascii_alphabetic() || (i != 0 && b.is_ascii_digit()))
        && !matches!(
            name,
            "auto"
                | "break"
                | "case"
                | "char"
                | "const"
                | "continue"
                | "default"
                | "do"
                | "double"
                | "else"
                | "enum"
                | "extern"
                | "float"
                | "for"
                | "goto"
                | "if"
                | "inline"
                | "int"
                | "long"
                | "register"
                | "restrict"
                | "return"
                | "short"
                | "signed"
                | "sizeof"
                | "static"
                | "struct"
                | "switch"
                | "typedef"
                | "union"
                | "unsigned"
                | "void"
                | "volatile"
                | "while"
                | "_Alignas"
                | "_Alignof"
                | "_Atomic"
                | "_Bool"
                | "_Complex"
                | "_Generic"
                | "_Imaginary"
                | "_Noreturn"
                | "_Static_assert"
                | "_Thread_local"
                | "alignas"
                | "alignof"
                | "bool"
                | "constexpr"
                | "false"
                | "nullptr"
                | "static_assert"
                | "thread_local"
                | "true"
                | "typeof"
                | "typeof_unqual"
        )
}

struct Decoder<'a> {
    input: &'a [u8],
    pos: usize,
    nodes: usize,
    index: &'a Index,
}

enum Type {
    Base(String),
    Pointer {
        qualifiers: &'static str,
        target: Box<Type>,
    },
    Array {
        count: usize,
        element: Box<Type>,
    },
    Function {
        cc: &'static str,
        args: Vec<Type>,
        void_args: bool,
        variadic: bool,
        result: Box<Type>,
    },
}

impl Decoder<'_> {
    fn byte(&mut self) -> Option<u8> {
        let b = *self.input.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn dt(&mut self) -> Option<usize> {
        let a = self.byte()?;
        let n = if a & 0x80 != 0 {
            let b = self.byte()?;
            if b == 0 {
                return None;
            }
            usize::from(a & 0x7f) | (usize::from(b) << 7)
        } else {
            usize::from(a)
        };
        n.checked_sub(1)
    }

    fn reference(&mut self, kind: Option<&str>, nested: bool) -> Option<String> {
        let len = self.dt()?;
        if len == 0 || len > 256 {
            return None;
        }
        let end = self.pos.checked_add(len)?;
        let payload = self.input.get(self.pos..end)?;
        self.pos = end;
        let payload = if nested && payload.first() == Some(&0x3d) {
            let mut inner = Decoder {
                input: payload,
                pos: 1,
                nodes: 0,
                index: self.index,
            };
            let name = inner.reference(kind, false)?;
            return (inner.pos == payload.len()).then_some(name);
        } else {
            payload
        };
        if let Some(bytes) = payload.strip_prefix(b"#") {
            let mut value = 0u32;
            for (i, &byte) in bytes.iter().enumerate() {
                if i >= 5 {
                    return None;
                }
                let shift = if byte & 0x80 == 0 { 6 } else { 7 };
                value = value
                    .checked_mul(1 << shift)?
                    .checked_add(u32::from(byte & if shift == 6 { 0x3f } else { 0x7f }))?;
                if shift == 6 {
                    return (i + 1 == bytes.len())
                        .then(|| self.index.resolve(value, kind).map(str::to_owned))
                        .flatten();
                }
            }
            None
        } else {
            let name = std::str::from_utf8(payload).ok()?;
            identifier(name).then(|| name.to_owned())
        }
    }

    fn ty(&mut self, depth: usize) -> Option<Type> {
        if depth >= MAX_DEPTH || self.nodes >= MAX_NODES {
            return None;
        }
        self.nodes += 1;
        let b = self.byte()?;
        let q = match b & 0xc0 {
            0 => "",
            0x40 => "const ",
            0x80 => "volatile ",
            _ => "const volatile ",
        };
        let code = b & 0x3f;
        let base = match code {
            0x01 => Some("void"),
            0x32 => Some("char"),
            0x12 => Some("signed char"),
            0x22 => Some("unsigned char"),
            // These fixed-width C typedefs are provided by <stdint.h>.
            0x13 => Some("int16_t"),
            0x23 => Some("uint16_t"),
            0x14 => Some("int32_t"),
            0x24 => Some("uint32_t"),
            0x15 => Some("int64_t"),
            0x25 => Some("uint64_t"),
            0x16 => Some("__int128"),
            0x26 => Some("unsigned __int128"),
            0x17 => Some("int"),
            0x27 => Some("unsigned int"),
            0x09 => Some("float"),
            0x19 => Some("double"),
            0x29 => Some("long double"),
            _ => None,
        };
        if let Some(base) = base {
            return Some(Type::Base(format!("{q}{base}")));
        }
        match code {
            0x0a => {
                let target = self.ty(depth + 1)?;
                Some(Type::Pointer {
                    qualifiers: q,
                    target: Box::new(target),
                })
            }
            0x1b if q.is_empty() => {
                let count = self.dt()?;
                let element = self.ty(depth + 1)?;
                if matches!(element, Type::Function { .. }) || is_void(&element) {
                    return None;
                }
                Some(Type::Array {
                    count,
                    element: Box::new(element),
                })
            }
            0x0c if q.is_empty() => {
                let cm = self.byte()?;
                if cm & 0x0f != 0 {
                    return None;
                }
                let (cc, void_args, variadic) = match cm {
                    0x20 => ("", true, false),
                    0x30 => ("__cdecl", false, false),
                    0x40 => ("__cdecl", false, true),
                    0x50 => ("__stdcall", false, false),
                    0x70 => ("__fastcall", false, false),
                    0x80 => ("__thiscall", false, false),
                    _ => return None,
                };
                let result = self.ty(depth + 1)?;
                if matches!(result, Type::Array { .. } | Type::Function { .. }) {
                    return None;
                }
                let count = if void_args { 0 } else { self.dt()? };
                if count > MAX_NODES - self.nodes || (variadic && count == 0) {
                    return None;
                }
                let mut args = Vec::with_capacity(count);
                for _ in 0..count {
                    let arg = self.ty(depth + 1)?;
                    if is_void(&arg) || matches!(arg, Type::Array { .. } | Type::Function { .. }) {
                        return None;
                    }
                    args.push(arg);
                }
                Some(Type::Function {
                    cc,
                    args,
                    void_args,
                    variadic,
                    result: Box::new(result),
                })
            }
            0x3d => {
                let name = self.reference(None, false)?;
                Some(Type::Base(format!("{q}{name}")))
            }
            0x0d | 0x1d | 0x2d => {
                if self.dt()? != 0 {
                    return None;
                }
                let kind = match code {
                    0x0d => "struct",
                    0x1d => "union",
                    _ => "enum",
                };
                let name = self.reference(Some(kind), true)?;
                Some(Type::Base(format!("{q}{kind} {name}")))
            }
            _ => None,
        }
    }
}

fn is_void(ty: &Type) -> bool {
    matches!(ty, Type::Base(base) if matches!(base.as_str(), "void" | "const void" | "volatile void" | "const volatile void"))
}

fn render(ty: &Type, declarator: String) -> Option<String> {
    if declarator.len() > MAX_OUTPUT {
        return None;
    }
    let rendered = match ty {
        Type::Base(base) => {
            if declarator.is_empty() {
                base.clone()
            } else {
                format!("{base} {declarator}")
            }
        }
        Type::Pointer { qualifiers, target } => {
            let pointer = if qualifiers.is_empty() {
                format!("*{declarator}")
            } else if declarator.is_empty() {
                format!("*{}", qualifiers.trim_end())
            } else {
                format!("*{qualifiers}{declarator}")
            };
            let pointer = if matches!(**target, Type::Array { .. } | Type::Function { .. }) {
                format!("({pointer})")
            } else {
                pointer
            };
            return render(target, pointer);
        }
        Type::Array { count, element } => {
            let bound = if *count == 0 {
                String::new()
            } else {
                count.to_string()
            };
            return render(element, format!("{declarator}[{bound}]"));
        }
        Type::Function {
            cc,
            args,
            void_args,
            variadic,
            result,
        } => {
            let mut params = String::new();
            if *void_args {
                params.push_str("void");
            }
            for arg in args {
                if !params.is_empty() {
                    params.push_str(", ");
                }
                params.push_str(&render(arg, String::new())?);
                if params.len() > MAX_OUTPUT {
                    return None;
                }
            }
            if *variadic {
                params.push_str(", ...");
            }
            let decl = if cc.is_empty() {
                format!("{declarator}({params})")
            } else {
                format!("{cc} {declarator}({params})")
            };
            return render(result, decl);
        }
    };
    (rendered.len() <= MAX_OUTPUT).then_some(rendered)
}

/// Decode one type prefix. The caller must check for trailing bytes and attributes.
pub(super) fn prefix(ty: &[u8], name: &str, index: &Index) -> Option<(String, usize)> {
    if !name.is_empty() && !identifier(name) {
        return None;
    }
    let mut decoder = Decoder {
        input: ty,
        pos: 0,
        nodes: 0,
        index,
    };
    let ty = decoder.ty(0)?;
    Some((render(&ty, name.to_owned())?, decoder.pos))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn index() -> Index {
        Index::new(&[(4, b"Node", &[0x0d, 9, 0x17], 1)], &[])
    }

    #[test]
    fn precedence_and_qualifiers() {
        for (bytes, expected) in [
            (&[0x4a, 0x17][..], "int *const T"),
            (&[0x13], "int16_t T"),
            (&[0x23], "uint16_t T"),
            (&[0x0a, 0x57], "const int *T"),
            (&[0x0a, 0x1b, 0x05, 0x17], "int (*T)[4]"),
            (&[0x1b, 0x05, 0x0a, 0x17], "int *T[4]"),
            (&[0x1b, 0x01, 0x17], "int T[]"),
            (
                &[0x0a, 0x0c, 0x70, 0x01, 0x03, 0x0a, 0x01, 0x0a, 0x01],
                "void __fastcall (*T)(void *, void *)",
            ),
            (
                &[0x0a, 0x0d, 0x01, 0x05, b'N', b'o', b'd', b'e'],
                "struct Node *T",
            ),
            (&[0x0c, 0x20, 0x17], "int T(void)"),
            (&[0x0c, 0x30, 0x17, 0x01], "int __cdecl T()"),
            (
                &[0x0c, 0x40, 0x17, 0x02, 0x0a, 0x72],
                "int __cdecl T(const char *, ...)",
            ),
        ] {
            assert_eq!(
                prefix(bytes, "T", &index()),
                Some((expected.to_owned(), bytes.len()))
            );
        }
    }
    #[test]
    fn fixed_width_integer_encodings() {
        // Hex-Rays typeinf.hpp integer flags; gcc.til's uint64_t record is 0x25:
        // https://github.com/Vector35/idb-rs/blob/1ef0859c7120d0b89f4feb4b197c66d8064a2469/src/snapshots/parse_til%40gcc.til__til.snap
        for (bytes, expected) in [
            (&[0x14][..], "int32_t T"),
            (&[0x24], "uint32_t T"),
            (&[0x15], "int64_t T"),
            (&[0x25], "uint64_t T"),
            (&[0x16], "__int128 T"),
            (&[0x26], "unsigned __int128 T"),
            (&[0x0a, 0x56], "const __int128 *T"),
            (&[0x1b, 0x03, 0x26], "unsigned __int128 T[2]"),
            (&[0x0a, 0xd4], "const volatile int32_t *T"),
            (&[0x1b, 0x03, 0x65], "const uint64_t T[2]"),
            (&[0x4a, 0x95], "volatile int64_t *const T"),
        ] {
            assert_eq!(
                prefix(bytes, "T", &index()),
                Some((expected.into(), bytes.len()))
            );
        }
        for bytes in [
            &[0x04][..],
            &[0x05],
            &[0x06],
            &[0x36],
            &[0x39],
            &[0x0a, 0x04],
        ] {
            assert!(prefix(bytes, "T", &index()).is_none(), "{bytes:02x?}");
        }
    }

    #[test]
    fn rejects_ambiguous_malformed_and_limits() {
        for bytes in [
            &[][..],
            &[0x0a],
            &[0x1b, 0x80],
            &[0x2b, 0x01, 0x17],
            &[0x0c, 0x10, 0x17],
            &[0x0c, 0x31, 0x17, 0x01],
            &[0x0c, 0x30, 0xfe, 0x17, 0x01],
            &[0x3d, 0x03, b'#', 5],
            &[0x3d, 0x04, b'i', b'n', b't'],
            &[0x0c, 0x40, 0x17, 0x01],
            &[0x1b, 0x02, 0x01],
            &[0x0c, 0x30, 0x17, 0x02, 0x01],
        ] {
            assert!(prefix(bytes, "T", &index()).is_none(), "{bytes:02x?}");
        }
        let mut deep = vec![0x0a; MAX_DEPTH];
        deep.push(0x17);
        assert!(prefix(&deep, "T", &index()).is_none());
        assert!(prefix(&[0x17], "_Atomic", &index()).is_none());
        assert_eq!(
            prefix(&[0x17, 0x17], "T", &index()),
            Some(("int T".into(), 1))
        );
    }

    #[test]
    fn ordinal_references_are_exact_and_kind_checked() {
        let index = index();
        for (bytes, expected) in [
            (&[0x3d, 3, b'#', 4][..], "Node T"),
            (&[0x0a, 0x0d, 1, 3, b'#', 4], "struct Node *T"),
            (&[0x0d, 1, 5, 0x3d, 3, b'#', 4], "struct Node T"),
            (&[0x1b, 3, 0x3d, 3, b'#', 4], "Node T[2]"),
            (&[0x0c, 0x20, 0x3d, 3, b'#', 4], "Node T(void)"),
        ] {
            assert_eq!(
                prefix(bytes, "T", &index),
                Some((expected.into(), bytes.len()))
            );
        }
        for bytes in [
            &[0x1d, 1, 3, b'#', 4][..],
            &[0x3d, 2, b'#'],
            &[0x3d, 3, b'#', 0x80],
            &[0x3d, 4, b'#', 4, 1],
            &[0x0d, 1, 6, 0x3d, 3, b'#', 4, 1],
            &[0x3d, 7, b'#', 0xff, 0xff, 0xff, 0xff, 0x3f],
        ] {
            assert!(prefix(bytes, "T", &index).is_none(), "{bytes:02x?}");
        }
    }
}
