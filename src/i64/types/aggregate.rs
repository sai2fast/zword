use std::collections::HashSet;

const MAX_MEMBERS: usize = 4096;
const MAX_NAME: usize = 256;
const MAX_OUTPUT: usize = 1024 * 1024;

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn byte(&mut self) -> Option<u8> {
        let byte = *self.bytes.get(self.pos)?;
        self.pos += 1;
        Some(byte)
    }

    fn dt(&mut self) -> Option<u32> {
        let first = self.byte()?;
        let value = if first & 0x80 != 0 {
            let second = self.byte()?;
            if second == 0 {
                return None;
            }
            u32::from(first & 0x7f) | (u32::from(second) << 7)
        } else {
            u32::from(first)
        };
        let value = value.checked_sub(1)?;
        (value <= 0x7ffe).then_some(value)
    }

    fn de(&mut self) -> Option<u32> {
        let mut value = 0u32;
        for _ in 0..5 {
            let byte = self.byte()?;
            let shift = if byte & 0x80 == 0 { 6 } else { 7 };
            value = value
                .checked_mul(1 << shift)?
                .checked_add(u32::from(byte & if shift == 6 { 0x3f } else { 0x7f }))?;
            if shift == 6 {
                return Some(value);
            }
        }
        None
    }

    fn name(&mut self) -> Option<&'a str> {
        let len = usize::try_from(self.dt()?).ok()?;
        if len == 0 || len > MAX_NAME {
            return None;
        }
        let end = self.pos.checked_add(len)?;
        let name = std::str::from_utf8(self.bytes.get(self.pos..end)?).ok()?;
        self.pos = end;
        super::expr::identifier(name).then_some(name)
    }
}

fn attribute(byte: u8) -> bool {
    matches!(
        byte,
        0xc0 | 0xc1 | 0xd0 | 0xd1 | 0xe0 | 0xe1 | 0xf0 | 0xf1 | 0xfe
    )
}

/// Render only definitions whose names, layout and value encoding are unambiguous.
pub(super) fn declaration(
    name: &str,
    ty: &[u8],
    fields: &[u8],
    storage: u8,
    index: &super::ordinal::Index,
) -> Option<String> {
    if name.len() > MAX_NAME || !super::expr::identifier(name) || !matches!(storage, 0 | 1) {
        return None;
    }
    let mut input = Reader { bytes: ty, pos: 0 };
    let kind = match input.byte()? {
        0x0d => "struct",
        0x1d => "union",
        0x2d => "enum",
        _ => return None,
    };
    let mut count = input.dt()?;
    if count == 0 {
        return None;
    }
    if count == 0x7ffe {
        count = input.de()?;
    }
    if kind != "enum" {
        // Explicit packing cannot be expressed as a plain C aggregate.
        if count & 7 != 0 {
            return None;
        }
        count >>= 3;
    }
    let count = usize::try_from(count).ok()?;
    if count == 0 || count > MAX_MEMBERS {
        return None;
    }
    let mut names = Reader {
        bytes: fields,
        pos: 0,
    };
    let mut seen = HashSet::new();
    let mut result = if storage == 1 {
        format!("typedef {kind} {name} {{\n")
    } else {
        format!("{kind} {name} {{\n")
    };
    let mut value = 0u32;
    if kind == "enum" {
        // Explicit sizes, bitmask groups and attributes cannot be represented here.
        let bte = input.byte()?;
        if bte & 0x9f != 0x80 {
            return None;
        }
    }
    for _ in 0..count {
        let field = names.name()?;
        if !seen.insert(field) || (kind == "enum" && storage == 1 && field == name) {
            return None;
        }
        if kind == "enum" {
            value = value.checked_add(input.de()?)?;
            // Without the TIL ABI header even the default enum width is unknown.
            if value > 127 {
                return None;
            }
            result.push_str(&format!("    {field} = {value},\n"));
        } else {
            let remaining = input.bytes.get(input.pos..)?;
            let first = *remaining.first()?;
            if attribute(first) || first & 0x3f == 0x01 || first & 0x0f == 0x0c {
                return None;
            }
            let (member, consumed) = super::expr::prefix(remaining, field, index)?;
            if member.contains("[]") {
                return None;
            }
            if consumed == 0 || consumed > remaining.len() {
                return None;
            }
            input.pos += consumed;
            if input
                .bytes
                .get(input.pos)
                .is_some_and(|&byte| attribute(byte))
            {
                return None;
            }
            result.push_str("    ");
            result.push_str(&member);
            result.push_str(";\n");
        }
        if result.len() > MAX_OUTPUT {
            return None;
        }
    }
    if input.pos != ty.len() || names.pos != fields.len() {
        return None;
    }
    if storage == 1 {
        result.push_str(&format!("}} {name};"));
    } else {
        result.push_str("};");
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::super::ordinal::Index;

    fn declaration(name: &str, ty: &[u8], fields: &[u8], storage: u8) -> Option<String> {
        super::declaration(name, ty, fields, storage, &Index::new(&[], &[]))
    }

    #[test]
    fn ordinary_definitions_and_storage() {
        assert_eq!(
            declaration("Pair", &[0x0d, 17, 0x17, 0x17], b"\x02a\x02b", 0).as_deref(),
            Some("struct Pair {\n    int a;\n    int b;\n};")
        );
        assert_eq!(
            declaration("Choice", &[0x1d, 9, 0x17], b"\x02x", 1).as_deref(),
            Some("typedef union Choice {\n    int x;\n} Choice;")
        );
        assert_eq!(
            declaration("E", &[0x2d, 3, 0x80, 1, 2], b"\x02A\x02B", 0).as_deref(),
            Some("enum E {\n    A = 1,\n    B = 3,\n};")
        );
    }

    #[test]
    fn resolves_ordinal_in_member() {
        let index = Index::new(&[(4, b"Node", &[0x0d, 9, 0x17], 0)], &[]);
        assert_eq!(
            super::declaration(
                "List",
                &[0x0d, 9, 0x0a, 0x0d, 1, 3, b'#', 4],
                b"\x05next",
                0,
                &index
            )
            .as_deref(),
            Some("struct List {\n    struct Node *next;\n};")
        );
        assert!(
            super::declaration(
                "List",
                &[0x0d, 9, 0x0a, 0x1d, 1, 3, b'#', 4],
                b"\x05next",
                0,
                &index
            )
            .is_none()
        );
    }

    #[test]
    fn rejects_ambiguous_or_malformed_definitions() {
        for (ty, names) in [
            (&[0x0d, 1][..], &b""[..]),
            (&[0x0d, 10, 0x17], &b"\x02a"[..]),
            (&[0x0d, 9, 0x17, 0xc0], &b"\x02a"[..]),
            (&[0x0d, 9, 0x17], &b"\x02a\x02b"[..]),
            (&[0x0d, 9, 0x17], &b"\x80"[..]),
            (&[0x0d, 17, 0x17, 0x17], &b"\x02a\x02a"[..]),
            (&[0x2d, 2, 0x81, 1], &b"\x02A"[..]),
            (&[0x2d, 2, 0x80, 0x80], &b"\x02A"[..]),
            (&[0x2d, 2, 0x80, 0x82, 0], &b"\x02A"[..]),
            (&[0x0d, 0x80, 0x80], &b""[..]),
        ] {
            assert!(declaration("T", ty, names, 0).is_none());
        }
        assert!(declaration("int", &[0x0d, 9, 0x17], b"\x02a", 0).is_none());
        assert!(declaration("T", &[0x0d, 9, 0x17], b"\x04int", 0).is_none());
        assert!(declaration("T", &[0x0d, 9, 0x17], b"\x02a", 2).is_none());
    }
}
