//! Qualified names of Microsoft Visual C++ decorated symbols.
//!
//! A decorated name such as `?Release@CFoo@@UEAAKXZ` spells the qualified
//! name `CFoo::Release` followed by an encoding of the function's type. Only
//! the qualified name is decoded here, in the spirit of the `itanium_name_only`
//! scheme of [`crate::symbols::demangle`]: the type encoding after the name is
//! not read, and a name whose scope cannot be read without decoding types
//! (template arguments, nested decorated names) is left alone.
//! [`function_signature`] reads the type encoding of a function name as
//! well, for the prototype it states.
//!
//! The grammar followed is the one the LLVM MicrosoftDemangle implementation
//! and Microsoft's `undname` agree on for the parts read here:
//!
//! ```text
//! decorated   := '?' unqualified scope* '@' type-encoding
//! unqualified := special | fragment | back-reference
//! special     := '?' operator-code        (only as the first name)
//! fragment    := identifier '@'
//! scope       := fragment | back-reference | '?A' anonymous-namespace
//! back-ref    := digit                    (one of the first ten fragments)
//! ```
//!
//! The work is linear in the input and bounded: names longer than
//! [`MAX_INPUT_BYTES`] or with more than [`MAX_PARTS`] scope parts are not
//! decoded, and the output is built from at most that many borrowed parts.

use crate::types::model::{DefKind, Encoding, Signature, Ty};

/// Longest decorated name decoded.
pub const MAX_INPUT_BYTES: usize = 1024;
/// Most name parts (the name and its scopes) decoded.
pub const MAX_PARTS: usize = 32;

/// The scheme name reported with a decoded name.
pub const SCHEME: &str = "msvc_name_only";

/// What the first name of a decorated symbol is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Special {
    Constructor,
    Destructor,
    Named(&'static str),
}

/// The special names of `?<code>` and `?_<code>` that a function can carry.
fn special(code: &[u8]) -> Option<(Special, usize)> {
    let named = |name| Some((Special::Named(name), 0));
    let (value, length) = match code {
        [b'0', ..] => (Some((Special::Constructor, 0)), 1),
        [b'1', ..] => (Some((Special::Destructor, 0)), 1),
        [b'2', ..] => (named("operator_new"), 1),
        [b'3', ..] => (named("operator_delete"), 1),
        [b'4', ..] => (named("operator_assign"), 1),
        [b'5', ..] => (named("operator_shift_right"), 1),
        [b'6', ..] => (named("operator_shift_left"), 1),
        [b'7', ..] => (named("operator_not"), 1),
        [b'8', ..] => (named("operator_equal"), 1),
        [b'9', ..] => (named("operator_not_equal"), 1),
        [b'A', ..] => (named("operator_index"), 1),
        [b'B', ..] => (named("operator_cast"), 1),
        [b'C', ..] => (named("operator_arrow"), 1),
        [b'D', ..] => (named("operator_star"), 1),
        [b'E', ..] => (named("operator_increment"), 1),
        [b'F', ..] => (named("operator_decrement"), 1),
        [b'G', ..] => (named("operator_minus"), 1),
        [b'H', ..] => (named("operator_plus"), 1),
        [b'I', ..] => (named("operator_and"), 1),
        [b'J', ..] => (named("operator_arrow_star"), 1),
        [b'K', ..] => (named("operator_divide"), 1),
        [b'L', ..] => (named("operator_modulo"), 1),
        [b'M', ..] => (named("operator_less"), 1),
        [b'N', ..] => (named("operator_less_equal"), 1),
        [b'O', ..] => (named("operator_greater"), 1),
        [b'P', ..] => (named("operator_greater_equal"), 1),
        [b'Q', ..] => (named("operator_comma"), 1),
        [b'R', ..] => (named("operator_call"), 1),
        [b'S', ..] => (named("operator_complement"), 1),
        [b'T', ..] => (named("operator_xor"), 1),
        [b'U', ..] => (named("operator_or"), 1),
        [b'V', ..] => (named("operator_logical_and"), 1),
        [b'W', ..] => (named("operator_logical_or"), 1),
        [b'X', ..] => (named("operator_multiply_assign"), 1),
        [b'Y', ..] => (named("operator_plus_assign"), 1),
        [b'Z', ..] => (named("operator_minus_assign"), 1),
        [b'_', second, ..] => (
            match second {
                b'0' => named("operator_divide_assign"),
                b'1' => named("operator_modulo_assign"),
                b'2' => named("operator_shift_right_assign"),
                b'3' => named("operator_shift_left_assign"),
                b'4' => named("operator_and_assign"),
                b'5' => named("operator_or_assign"),
                b'6' => named("operator_xor_assign"),
                b'7' => named("vftable"),
                b'8' => named("vbtable"),
                b'9' => named("vcall"),
                b'D' => named("vbase_destructor"),
                b'E' => named("vector_deleting_destructor"),
                b'F' => named("default_constructor_closure"),
                b'G' => named("scalar_deleting_destructor"),
                b'H' => named("vector_constructor_iterator"),
                b'I' => named("vector_destructor_iterator"),
                b'J' => named("vector_vbase_constructor_iterator"),
                b'L' => named("eh_vector_constructor_iterator"),
                b'M' => named("eh_vector_destructor_iterator"),
                b'N' => named("eh_vector_vbase_constructor_iterator"),
                b'O' => named("copy_constructor_closure"),
                b'U' => named("operator_new_array"),
                b'V' => named("operator_delete_array"),
                _ => None,
            },
            2,
        ),
        _ => (None, 0),
    };
    value.map(|(special, _)| (special, length))
}

/// An identifier fragment: the bytes before the next `@`, which must be
/// characters of a C++ identifier.
fn fragment(input: &[u8]) -> Option<(&str, usize)> {
    let end = input.iter().position(|&byte| byte == b'@')?;
    let text = &input[..end];
    if text.is_empty()
        || text[0].is_ascii_digit()
        || !text
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'$'))
    {
        return None;
    }
    Some((std::str::from_utf8(text).ok()?, end + 1))
}

/// Record a simple name in the back-reference table: the first ten
/// distinct names, in order. A name already in the table takes no new slot
/// (LLVM `MicrosoftDemangle`'s `memorizeString`).
fn memorize<'a>(seen: &mut Vec<&'a str>, text: &'a str) {
    if seen.len() < 10 && !seen.contains(&text) {
        seen.push(text);
    }
}

/// A decorated name read up to its type encoding.
struct Parsed<'a> {
    first: Option<Special>,
    /// The name (unless special) and then the scopes from the innermost out.
    parts: Vec<&'a str>,
    /// The name back-reference table, which the type encoding shares.
    seen: Vec<&'a str>,
    /// Where the type encoding starts.
    at: usize,
}

impl Parsed<'_> {
    /// The unqualified name and its scopes, innermost first.
    fn leaf_and_scopes(&self) -> Option<(String, &[&str])> {
        let parts = &self.parts;
        Some(match self.first {
            None => (parts.first()?.to_string(), &parts[1..]),
            Some(Special::Constructor) => ((*parts.first()?).to_owned(), &parts[..]),
            Some(Special::Destructor) => (format!("~{}", parts.first()?), &parts[..]),
            Some(Special::Named(text)) => (text.to_owned(), &parts[..]),
        })
    }
}

/// The qualified name of a Microsoft decorated symbol, outermost scope
/// first and joined by `::`. `None` for anything that is not a decorated
/// name this module reads.
pub fn qualified_name(name: &str) -> Option<String> {
    let parsed = parse(name)?;
    let (leaf, scopes) = parsed.leaf_and_scopes()?;
    Some(join(scopes, &leaf))
}

/// `scopes` (innermost first) and `leaf` joined outermost first by `::`.
fn join(scopes: &[&str], leaf: &str) -> String {
    let mut out = String::new();
    for scope in scopes.iter().rev() {
        out.push_str(scope);
        out.push_str("::");
    }
    out.push_str(leaf);
    out
}

fn parse(name: &str) -> Option<Parsed<'_>> {
    let bytes = name.as_bytes();
    if bytes.len() > MAX_INPUT_BYTES || bytes.first() != Some(&b'?') {
        return None;
    }
    let mut at = 1;
    // Fragments seen so far, which a digit refers back to.
    let mut seen: Vec<&str> = Vec::new();
    let mut first: Option<Special> = None;
    let mut parts: Vec<&str> = Vec::new();
    if bytes.get(at) == Some(&b'?') {
        // `??$` is a template name and `??_C`/`??_R` are data. Neither is
        // read.
        let (kind, length) = special(bytes.get(at + 1..)?)?;
        first = Some(kind);
        at += 1 + length;
    } else {
        let (text, length) = fragment(&bytes[at..])?;
        memorize(&mut seen, text);
        parts.push(text);
        at += length;
    }
    loop {
        if parts.len() + usize::from(first.is_some()) > MAX_PARTS {
            return None;
        }
        match bytes.get(at)? {
            b'@' => {
                at += 1;
                break;
            }
            digit @ b'0'..=b'9' => {
                let text = seen.get(usize::from(digit - b'0'))?;
                parts.push(text);
                at += 1;
            }
            b'?' => {
                // An anonymous namespace `?A0x<hex>@` is the one nested form
                // read; templates and nested decorated names are not.
                let rest = &bytes[at + 1..];
                if rest.first() != Some(&b'A') {
                    return None;
                }
                let tag = &rest[1..];
                let end = tag.iter().position(|&byte| byte == b'@')?;
                if !tag[..end].iter().all(u8::is_ascii_alphanumeric) {
                    return None;
                }
                parts.push("anonymous_namespace");
                // The namespace's key takes a back-reference slot, as
                // every simple name does.
                memorize(&mut seen, std::str::from_utf8(&tag[..end]).ok()?);
                at += 2 + end + 1;
            }
            _ => {
                let (text, length) = fragment(&bytes[at..])?;
                memorize(&mut seen, text);
                parts.push(text);
                at += length;
            }
        }
    }
    // A name with no type encoding after it is not a decorated function or
    // object name.
    if at >= bytes.len() {
        return None;
    }
    Some(Parsed {
        first,
        parts,
        seen,
        at,
    })
}

/// Most parameters read from one decorated name.
pub const MAX_PARAMS: usize = 64;
/// Deepest nesting of pointers and function pointers read.
const MAX_TYPE_DEPTH: usize = 16;

/// The prototype a decorated function name states, as zword's type model
/// spells it: the parameter types (with `this` first for a non-static
/// member, typed as a pointer to its class), the return type and the
/// calling convention. Parameter names other than `this` are empty: the
/// decoration does not carry them.
///
/// `pointer_size` is the image's pointer width in bytes. `None` for a
/// name this module does not read in full: a data symbol, a template, a
/// thunk, a member pointer, an array, or any type code not listed in
/// [`Reader::ty`]. A prototype is either read whole or not at all, so a
/// caller never shows a guessed parameter.
pub fn function_signature(name: &str, pointer_size: u32) -> Option<Signature> {
    let parsed = parse(name)?;
    let (_, scopes) = parsed.leaf_and_scopes()?;
    let class = (!scopes.is_empty()).then(|| join(&scopes[1..], scopes[0]));
    let mut reader = Reader {
        bytes: name.as_bytes(),
        at: parsed.at,
        names: parsed.seen.clone(),
        types: Vec::new(),
        pointer_size,
        depth: 0,
    };
    // The function's access and kind.
    let (member, _virtual) = match reader.next()? {
        b'A' | b'B' | b'I' | b'J' | b'Q' | b'R' => (true, false),
        b'E' | b'F' | b'M' | b'N' | b'U' | b'V' => (true, true),
        b'C' | b'D' | b'K' | b'L' | b'S' | b'T' => (false, false),
        b'Y' | b'Z' => (false, false),
        // Thunks (`G`, `H`, `O`, `P`, `W`, `X`, `$`) adjust `this` first.
        _ => return None,
    };
    if member && class.is_none() {
        return None;
    }
    let mut this_const = false;
    if member {
        // `E` (__ptr64), `I` (__restrict), `F` (__unaligned), then the
        // qualifiers of `this`'s class.
        while matches!(reader.peek()?, b'E' | b'I' | b'F') {
            reader.at += 1;
        }
        this_const = match reader.next()? {
            b'A' | b'C' => false,
            b'B' | b'D' => true,
            _ => return None,
        };
    }
    let calling_convention = reader.calling_convention()?;
    let special = matches!(
        parsed.first,
        Some(Special::Constructor | Special::Destructor)
    );
    let ret = if reader.peek()? == b'@' && special {
        reader.at += 1;
        None
    } else {
        match reader.return_type()? {
            Ty::Void => None,
            ty => Some(ty),
        }
    };
    let (params, variadic) = reader.params()?;
    // The exception specification: `Z` for none, the only one compilers
    // emit.
    if reader.next()? != b'Z' || reader.at != reader.bytes.len() {
        return None;
    }
    let mut signature = Signature {
        ret,
        params: params.into_iter().map(|ty| (String::new(), ty)).collect(),
        variadic,
        calling_convention: Some(calling_convention.to_owned()),
    };
    if member {
        let class = Ty::Named {
            kind: DefKind::Struct,
            name: class?,
        };
        let class = if this_const {
            Ty::Qualified {
                ty: Box::new(class),
                is_const: true,
                is_volatile: false,
            }
        } else {
            class
        };
        signature.params.insert(
            0,
            (
                "this".to_owned(),
                Ty::Pointer {
                    to: Box::new(class),
                    size: pointer_size,
                    reference: false,
                },
            ),
        );
    }
    Some(signature)
}

/// A cursor over a type encoding, with the two back-reference tables.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    /// Simple names, shared with the symbol's own name.
    names: Vec<&'a str>,
    /// Parameter types longer than one character, the first ten.
    types: Vec<Ty>,
    pointer_size: u32,
    depth: usize,
}

fn base(name: &str, size: u32, encoding: Encoding) -> Ty {
    Ty::Base {
        name: name.to_owned(),
        size,
        encoding,
    }
}

impl<'a> Reader<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.at += 1;
        Some(byte)
    }

    fn calling_convention(&mut self) -> Option<&'static str> {
        Some(match self.next()? {
            b'A' | b'B' => "cdecl",
            b'C' | b'D' => "pascal",
            b'E' | b'F' => "thiscall",
            b'G' | b'H' => "stdcall",
            b'I' | b'J' => "fastcall",
            b'Q' => "vectorcall",
            _ => return None,
        })
    }

    /// A return type: an optional `?A`/`?B` storage class (a class
    /// returned by value, `const` for `B`), then a type.
    fn return_type(&mut self) -> Option<Ty> {
        if self.peek()? == b'?' {
            self.at += 1;
            let is_const = match self.next()? {
                b'A' => false,
                b'B' => true,
                _ => return None,
            };
            return Some(qualify(self.ty()?, is_const, false));
        }
        self.ty()
    }

    /// The parameter list: `X` for none, else types up to `@` (or `Z` for
    /// a trailing `...`).
    fn params(&mut self) -> Option<(Vec<Ty>, bool)> {
        if self.peek()? == b'X' {
            self.at += 1;
            return Some((Vec::new(), false));
        }
        let mut params = Vec::new();
        loop {
            match self.peek()? {
                b'@' => {
                    self.at += 1;
                    return Some((params, false));
                }
                b'Z' => {
                    self.at += 1;
                    return Some((params, true));
                }
                digit @ b'0'..=b'9' => {
                    self.at += 1;
                    params.push(self.types.get(usize::from(digit - b'0'))?.clone());
                }
                _ => {
                    let start = self.at;
                    let ty = self.ty()?;
                    if self.at - start > 1 && self.types.len() < 10 {
                        self.types.push(ty.clone());
                    }
                    params.push(ty);
                }
            }
            if params.len() > MAX_PARAMS {
                return None;
            }
        }
    }

    fn ty(&mut self) -> Option<Ty> {
        self.depth += 1;
        if self.depth > MAX_TYPE_DEPTH {
            return None;
        }
        let ty = self.ty_inner();
        self.depth -= 1;
        ty
    }

    fn ty_inner(&mut self) -> Option<Ty> {
        use Encoding::*;
        Some(match self.next()? {
            b'X' => Ty::Void,
            b'C' => base("signed char", 1, SignedChar),
            b'D' => base("char", 1, SignedChar),
            b'E' => base("unsigned char", 1, UnsignedChar),
            b'F' => base("short", 2, Signed),
            b'G' => base("unsigned short", 2, Unsigned),
            b'H' => base("int", 4, Signed),
            b'I' => base("unsigned int", 4, Unsigned),
            b'J' => base("long", 4, Signed),
            b'K' => base("unsigned long", 4, Unsigned),
            b'M' => base("float", 4, Float),
            b'N' => base("double", 8, Float),
            // MSVC's long double is a double.
            b'O' => base("long double", 8, Float),
            b'_' => match self.next()? {
                b'D' => base("__int8", 1, Signed),
                b'E' => base("unsigned __int8", 1, Unsigned),
                b'F' => base("__int16", 2, Signed),
                b'G' => base("unsigned __int16", 2, Unsigned),
                b'H' => base("__int32", 4, Signed),
                b'I' => base("unsigned __int32", 4, Unsigned),
                b'J' => base("__int64", 8, Signed),
                b'K' => base("unsigned __int64", 8, Unsigned),
                b'L' => base("__int128", 16, Signed),
                b'M' => base("unsigned __int128", 16, Unsigned),
                b'N' => base("bool", 1, Bool),
                b'Q' => base("char8_t", 1, UnsignedChar),
                b'S' => base("char16_t", 2, Unsigned),
                b'U' => base("char32_t", 4, Unsigned),
                b'W' => base("wchar_t", 2, Unsigned),
                _ => return None,
            },
            b'T' => self.named(DefKind::Union)?,
            b'U' | b'V' => self.named(DefKind::Struct)?,
            b'W' => {
                // `W4`: an enum with an int underlying type, the only one
                // MSVC emits for a plain enum.
                if self.next()? != b'4' {
                    return None;
                }
                self.named(DefKind::Enum)?
            }
            pointer @ (b'P' | b'Q' | b'R' | b'S' | b'A') => self.pointer(pointer == b'A')?,
            b'$' => {
                // `$$Q`: an rvalue reference. Other `$` codes (nullptr_t,
                // template parameters, function types) are not read.
                if self.next()? != b'$' || self.next()? != b'Q' {
                    return None;
                }
                self.pointer(true)?
            }
            _ => return None,
        })
    }

    /// A pointer or reference: `6` for a function pointer, else the
    /// `__ptr64` and other modifiers, the pointee's qualifiers and the
    /// pointee.
    fn pointer(&mut self, reference: bool) -> Option<Ty> {
        if self.peek()? == b'6' {
            self.at += 1;
            let calling_convention = self.calling_convention()?;
            let ret = match self.return_type()? {
                Ty::Void => None,
                ty => Some(ty),
            };
            let (params, variadic) = self.params()?;
            if self.next()? != b'Z' {
                return None;
            }
            let function = Signature {
                ret,
                params: params.into_iter().map(|ty| (String::new(), ty)).collect(),
                variadic,
                calling_convention: Some(calling_convention.to_owned()),
            };
            return Some(Ty::Pointer {
                to: Box::new(Ty::Function(Box::new(function))),
                size: self.pointer_size,
                reference,
            });
        }
        while matches!(self.peek()?, b'E' | b'I' | b'F') {
            self.at += 1;
        }
        let (is_const, is_volatile) = match self.next()? {
            b'A' => (false, false),
            b'B' => (true, false),
            b'C' => (false, true),
            b'D' => (true, true),
            _ => return None,
        };
        // An array pointee (`Y`) and member pointers are not read.
        if self.peek()? == b'Y' {
            return None;
        }
        let to = qualify(self.ty()?, is_const, is_volatile);
        Some(Ty::Pointer {
            to: Box::new(to),
            size: self.pointer_size,
            reference,
        })
    }

    /// A class, struct, union or enum name: fragments and back-references
    /// up to `@`, joined outermost first.
    fn named(&mut self, kind: DefKind) -> Option<Ty> {
        let mut parts: Vec<&'a str> = Vec::new();
        loop {
            if parts.len() > MAX_PARTS {
                return None;
            }
            match self.peek()? {
                b'@' => {
                    self.at += 1;
                    break;
                }
                digit @ b'0'..=b'9' => {
                    self.at += 1;
                    parts.push(self.names.get(usize::from(digit - b'0'))?);
                }
                // Templates and anonymous namespaces in a type name are
                // not read.
                b'?' => return None,
                _ => {
                    let bytes: &'a [u8] = self.bytes;
                    let (text, length) = fragment(&bytes[self.at..])?;
                    memorize(&mut self.names, text);
                    parts.push(text);
                    self.at += length;
                }
            }
        }
        let (leaf, scopes) = parts.split_first()?;
        Some(Ty::Named {
            kind,
            name: join(scopes, leaf),
        })
    }
}

/// `ty` with `const` and `volatile` added when either is set.
fn qualify(ty: Ty, is_const: bool, is_volatile: bool) -> Ty {
    if is_const || is_volatile {
        Ty::Qualified {
            ty: Box::new(ty),
            is_const,
            is_volatile,
        }
    } else {
        ty
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values are the qualified names `undname` prints for these
    // decorations (the type part is the documented encoding: `YAXXZ` is a
    // `void __cdecl f(void)`, `UEAAKXZ` a public virtual `ULONG` member
    // without parameters).
    #[test]
    fn decodes_plain_member_and_namespace_names() {
        assert_eq!(qualified_name("?f@@YAXXZ").as_deref(), Some("f"));
        assert_eq!(
            qualified_name("?Release@CFoo@@UEAAKXZ").as_deref(),
            Some("CFoo::Release")
        );
        assert_eq!(
            qualified_name("?Get@Inner@Outer@ns@@QEAAHXZ").as_deref(),
            Some("ns::Outer::Inner::Get")
        );
    }

    #[test]
    fn decodes_constructors_destructors_and_operators() {
        assert_eq!(
            qualified_name("??0CFoo@@QEAA@XZ").as_deref(),
            Some("CFoo::CFoo")
        );
        assert_eq!(
            qualified_name("??1CFoo@@UEAA@XZ").as_deref(),
            Some("CFoo::~CFoo")
        );
        assert_eq!(
            qualified_name("??_GCFoo@@UEAAPEAXI@Z").as_deref(),
            Some("CFoo::scalar_deleting_destructor")
        );
        assert_eq!(
            qualified_name("??2@YAPEAX_K@Z").as_deref(),
            Some("operator_new")
        );
        assert_eq!(
            qualified_name("??4CFoo@@QEAAAEAV0@AEBV0@@Z").as_deref(),
            Some("CFoo::operator_assign")
        );
    }

    #[test]
    fn follows_back_references_and_anonymous_namespaces() {
        // `1` repeats the second fragment, `Outer`.
        assert_eq!(
            qualified_name("?a@Outer@1@@YAXXZ").as_deref(),
            Some("Outer::Outer::a")
        );
        assert_eq!(
            qualified_name("?Helper@?A0x1b2c3d4e@@YAXXZ").as_deref(),
            Some("anonymous_namespace::Helper")
        );
        // The anonymous namespace's key is back-reference 1, so `2` names
        // `Cls` (table: `f`, `0x1b2c3d4e`, `Cls`).
        assert_eq!(
            qualified_name("?f@?A0x1b2c3d4e@Cls@2@@YAXXZ").as_deref(),
            Some("Cls::Cls::anonymous_namespace::f")
        );
        // A repeated simple name takes no second slot: `Outer` is 1 and
        // `Inner` is 2.
        assert_eq!(
            qualified_name("?a@Outer@Outer@Inner@2@@YAXXZ").as_deref(),
            Some("Inner::Inner::Outer::Outer::a")
        );
    }

    #[test]
    fn leaves_what_it_does_not_read() {
        // Not decorated, templates, string literals, missing type encoding.
        assert_eq!(qualified_name("CreateFileW"), None);
        assert_eq!(qualified_name("??$Make@H@@YAXXZ"), None);
        assert_eq!(qualified_name("?Get@?$Box@H@@QEAAHXZ"), None);
        assert_eq!(qualified_name("??_C@_05ABCDEF@hello@"), None);
        assert_eq!(qualified_name("?f@@"), None);
        assert_eq!(qualified_name("?"), None);
        assert_eq!(qualified_name("?9bad@@YAXXZ"), None);
        // A back reference to a fragment that was never seen.
        assert_eq!(qualified_name("?a@5@@YAXXZ"), None);
    }

    #[test]
    fn hostile_input_is_bounded() {
        let deep = format!("?a@{}@YAXXZ", "b@".repeat(40));
        assert_eq!(qualified_name(&deep), None);
        let long = format!("?{}@@YAXXZ", "x".repeat(MAX_INPUT_BYTES));
        assert_eq!(qualified_name(&long), None);
        // Back references cannot grow the output beyond the part bound.
        let refs = format!("?a@b@{}@YAXXZ", "0".repeat(200));
        assert_eq!(qualified_name(&refs), None);
        assert!(qualified_name(&format!("?a@b@{}@YAXXZ", "0".repeat(20))).is_some());
    }

    fn int() -> Ty {
        base("int", 4, Encoding::Signed)
    }

    fn named(kind: DefKind, name: &str) -> Ty {
        Ty::Named {
            kind,
            name: name.to_owned(),
        }
    }

    fn pointer(to: Ty) -> Ty {
        Ty::Pointer {
            to: Box::new(to),
            size: 8,
            reference: false,
        }
    }

    fn types(signature: &Signature) -> Vec<&Ty> {
        signature.params.iter().map(|(_, ty)| ty).collect()
    }

    // Expected prototypes are what `undname` prints for these decorations,
    // e.g. `?AddDevice@DXGPROCESS@@QEAAXPEAVDXGDEVICE@@@Z` is
    // `public: void __cdecl DXGPROCESS::AddDevice(class DXGDEVICE * __ptr64) __ptr64`.
    #[test]
    fn reads_a_member_function_with_this_first() {
        let signature =
            function_signature("?AddDevice@DXGPROCESS@@QEAAXPEAVDXGDEVICE@@@Z", 8).unwrap();
        assert_eq!(signature.ret, None);
        assert_eq!(signature.calling_convention.as_deref(), Some("cdecl"));
        assert_eq!(signature.params[0].0, "this");
        assert_eq!(signature.params[1].0, "");
        assert_eq!(
            types(&signature),
            [
                &pointer(named(DefKind::Struct, "DXGPROCESS")),
                &pointer(named(DefKind::Struct, "DXGDEVICE")),
            ]
        );
    }

    #[test]
    fn reads_const_members_statics_and_globals() {
        // `public: unsigned long __cdecl CFoo::Count(void) const`
        let constant = function_signature("?Count@CFoo@@QEBAKXZ", 8).unwrap();
        assert_eq!(
            types(&constant),
            [&pointer(Ty::Qualified {
                ty: Box::new(named(DefKind::Struct, "CFoo")),
                is_const: true,
                is_volatile: false,
            })]
        );
        assert_eq!(
            constant.ret,
            Some(base("unsigned long", 4, Encoding::Unsigned))
        );
        // `public: static int __cdecl CFoo::Make(int, int)`: no `this`.
        let stat = function_signature("?Make@CFoo@@SAHHH@Z", 8).unwrap();
        assert_eq!(types(&stat), [&int(), &int()]);
        // `long __cdecl DxgkThing(struct _DEVICE_OBJECT * __ptr64, unsigned __int64)`
        let global = function_signature("?DxgkThing@@YAJPEAU_DEVICE_OBJECT@@_K@Z", 8).unwrap();
        assert_eq!(global.ret, Some(base("long", 4, Encoding::Signed)));
        assert_eq!(
            types(&global),
            [
                &pointer(named(DefKind::Struct, "_DEVICE_OBJECT")),
                &base("unsigned __int64", 8, Encoding::Unsigned),
            ]
        );
    }

    #[test]
    fn reads_constructors_destructors_and_operators() {
        let constructor = function_signature("??0CFoo@@QEAA@XZ", 8).unwrap();
        assert_eq!(constructor.ret, None);
        assert_eq!(
            types(&constructor),
            [&pointer(named(DefKind::Struct, "CFoo"))]
        );
        let destructor = function_signature("??1CFoo@@UEAA@XZ", 8).unwrap();
        assert_eq!(destructor.params.len(), 1);
        // `public: virtual void * __ptr64 __cdecl CFoo::`scalar deleting destructor'(unsigned int)`
        let deleting = function_signature("??_GCFoo@@UEAAPEAXI@Z", 8).unwrap();
        assert_eq!(deleting.ret, Some(pointer(Ty::Void)));
        assert_eq!(
            types(&deleting),
            [
                &pointer(named(DefKind::Struct, "CFoo")),
                &base("unsigned int", 4, Encoding::Unsigned),
            ]
        );
        // `public: class CFoo & __ptr64 __cdecl CFoo::operator=(class CFoo const & __ptr64)`:
        // `V0@` refers back to `CFoo`.
        let assign = function_signature("??4CFoo@@QEAAAEAV0@AEBV0@@Z", 8).unwrap();
        let reference = |to| Ty::Pointer {
            to: Box::new(to),
            size: 8,
            reference: true,
        };
        assert_eq!(assign.ret, Some(reference(named(DefKind::Struct, "CFoo"))));
        assert_eq!(
            types(&assign)[1],
            &reference(Ty::Qualified {
                ty: Box::new(named(DefKind::Struct, "CFoo")),
                is_const: true,
                is_volatile: false,
            })
        );
    }

    #[test]
    fn follows_type_back_references_enums_and_function_pointers() {
        // `void __cdecl f(struct S * __ptr64, struct S * __ptr64)`: `0`
        // repeats the first parameter type.
        let repeated = function_signature("?f@@YAXPEAUS@@0@Z", 8).unwrap();
        assert_eq!(repeated.params.len(), 2);
        assert_eq!(repeated.params[0].1, repeated.params[1].1);
        // `void __cdecl g(enum _POOL_TYPE, unsigned short const * __ptr64, ...)`
        let mixed = function_signature("?g@@YAXW4_POOL_TYPE@@PEBGZZ", 8).unwrap();
        assert!(mixed.variadic);
        assert_eq!(mixed.params[0].1, named(DefKind::Enum, "_POOL_TYPE"));
        // `void __cdecl h(long (__cdecl*)(void * __ptr64))`
        let callback = function_signature("?h@@YAXP6AJPEAX@Z@Z", 8).unwrap();
        let Ty::Pointer { to, .. } = &callback.params[0].1 else {
            panic!("{callback:?}");
        };
        let Ty::Function(inner) = &**to else {
            panic!("{to:?}");
        };
        assert_eq!(inner.ret, Some(base("long", 4, Encoding::Signed)));
        assert_eq!(inner.params.len(), 1);
        // 32-bit: no `E` modifier and four-byte pointers;
        // `void __thiscall C::m(int *)`.
        let x86 = function_signature("?m@C@@QAEXPAH@Z", 4).unwrap();
        assert_eq!(x86.calling_convention.as_deref(), Some("thiscall"));
        assert_eq!(
            x86.params[1].1,
            Ty::Pointer {
                to: Box::new(int()),
                size: 4,
                reference: false
            }
        );
    }

    #[test]
    fn reads_nothing_it_cannot_read_in_full() {
        // C names, data, templates, thunks, member pointers, arrays,
        // truncated input and trailing bytes.
        for name in [
            "DxgkCreateAllocation",
            "?g_count@@3HA",
            "??$Make@H@@YAXXZ",
            "?f@@YAXV?$Box@H@@@Z",
            "?f@C@@WEAAXXZ",
            "?f@@YAXP8C@@EAAXXZ@Z",
            "?f@@YAXPEAY01H@Z",
            "?f@@YAXPEAU",
            "?f@@YAXXZZ",
            "?f@@YAX0@Z",
        ] {
            assert_eq!(function_signature(name, 8), None, "{name}");
        }
    }

    #[test]
    fn hostile_types_are_bounded() {
        let deep = format!("?f@@YAX{}H@Z", "PEA".repeat(MAX_TYPE_DEPTH + 1));
        assert_eq!(function_signature(&deep, 8), None);
        let wide = format!("?f@@YAX{}@Z", "H".repeat(MAX_PARAMS + 1));
        assert_eq!(function_signature(&wide, 8), None);
        let fits = format!("?f@@YAX{}@Z", "H".repeat(MAX_PARAMS));
        assert_eq!(
            function_signature(&fits, 8).unwrap().params.len(),
            MAX_PARAMS
        );
    }
}
