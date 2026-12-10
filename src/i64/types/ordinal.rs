use std::collections::HashMap;

struct Record {
    name: String,
    kind: Option<&'static str>,
    generic: bool,
}

pub(super) struct Index {
    records: HashMap<u32, Option<Record>>,
    aliases: HashMap<u32, Option<u32>>,
}

impl Index {
    pub(super) fn new(records: &[(u64, &[u8], &[u8], u8)], aliases: &[(u32, u32)]) -> Self {
        let mut index = Self {
            records: HashMap::new(),
            aliases: HashMap::new(),
        };
        for &(ordinal, name, ty, storage) in records {
            let Ok(ordinal) = u32::try_from(ordinal) else {
                continue;
            };
            let record = std::str::from_utf8(name)
                .ok()
                .filter(|name| super::expr::identifier(name))
                .map(|name| Record {
                    name: name.to_owned(),
                    kind: tag_kind(ty),
                    generic: storage == 1 || (storage == 0 && non_tag_type(ty)),
                });
            index
                .records
                .entry(ordinal)
                .and_modify(|entry| *entry = None)
                .or_insert(record);
        }
        for &(source, destination) in aliases {
            index
                .aliases
                .entry(source)
                .and_modify(|entry| *entry = None)
                .or_insert(Some(destination));
        }
        index
    }

    pub(super) fn resolve(&self, mut ordinal: u32, kind: Option<&str>) -> Option<&str> {
        let mut visited = [0; 128];
        // shortcut: alias chains over 128 links remain raw, unless longer chains are needed.
        for depth in 0..visited.len() {
            if visited[..depth].contains(&ordinal) {
                return None;
            }
            visited[depth] = ordinal;
            // A duplicate or invalid record remains ambiguous even when it has an alias.
            if self.records.get(&ordinal).is_some_and(Option::is_none) {
                return None;
            }
            if let Some(destination) = self.aliases.get(&ordinal) {
                ordinal = (*destination)?;
                continue;
            }
            let record = self.records.get(&ordinal)?.as_ref()?;
            if (kind.is_some() && kind != record.kind) || (kind.is_none() && !record.generic) {
                return None;
            }
            return Some(&record.name);
        }
        None
    }
}

fn tag_kind(ty: &[u8]) -> Option<&'static str> {
    let kind = match ty.first()? & 0x3f {
        0x0d => "struct",
        0x1d => "union",
        0x2d => "enum",
        _ => return None,
    };
    // A zero DT is a reference to a different tag, not a definition of this name.
    let first = *ty.get(1)?;
    let encoded = if first & 0x80 == 0 {
        u32::from(first)
    } else {
        u32::from(first & 0x7f) | (u32::from(*ty.get(2)?) << 7)
    };
    (encoded > 1).then_some(kind)
}

fn non_tag_type(ty: &[u8]) -> bool {
    match ty.first().map(|byte| byte & 0x3f) {
        Some(0x0d | 0x1d | 0x2d) => ty.get(1) == Some(&1),
        Some(_) => true,
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::Index;

    #[test]
    fn forward_records_aliases_and_tag_kinds() {
        let records: &[(u64, &[u8], &[u8], u8)] = &[
            (1, b"First", &[0x3d, 3, b'#', 2], 1),
            (2, b"Node", &[0x0d, 9, 0x17], 0),
            (3, b"Choice", &[0x1d, 9, 0x17], 0),
            (4, b"Color", &[0x2d, 2, 0x80, 1], 0),
            (5, b"Other", &[0x0d, 1, 5, b'N', b'o', b'd', b'e'], 1),
            (6, b"TypedefNode", &[0x0d, 9, 0x17], 1),
            (7, b"NoTypedef", &[0x17], 0),
            (8, b"UnknownStorage", &[0x17], 2),
            (9, b"TruncatedTag", &[0x0d], 0),
            (12, b"TagAlias", &[0x0d, 1, 5, b'N', b'o', b'd', b'e'], 0),
        ];
        let index = Index::new(records, &[(10, 11), (11, 2)]);
        assert_eq!(index.resolve(2, None), None);
        assert_eq!(index.resolve(10, None), None);
        assert_eq!(index.resolve(6, None), Some("TypedefNode"));
        assert_eq!(index.resolve(7, None), Some("NoTypedef"));
        assert_eq!(index.resolve(8, None), None);
        assert_eq!(index.resolve(9, None), None);
        assert_eq!(index.resolve(12, None), Some("TagAlias"));
        assert_eq!(index.resolve(10, Some("struct")), Some("Node"));
        assert_eq!(index.resolve(3, Some("union")), Some("Choice"));
        assert_eq!(index.resolve(4, Some("enum")), Some("Color"));
        assert_eq!(index.resolve(2, Some("union")), None);
        assert_eq!(index.resolve(1, Some("struct")), None);
        assert_eq!(index.resolve(5, Some("struct")), None);
        assert_eq!(index.resolve(5, None), Some("Other"));
    }

    #[test]
    fn rejects_missing_cycles_duplicates_and_invalid_names() {
        let records: &[(u64, &[u8], &[u8], u8)] = &[
            (1, b"Good", &[0x17], 1),
            (2, b"A", &[0x17], 1),
            (2, b"B", &[0x17], 1),
            (3, b"bad-name", &[0x17], 1),
            (4, b"int", &[0x17], 1),
            (5, b"\xff", &[0x17], 1),
            (u64::from(u32::MAX) + 1, b"TooLarge", &[0x17], 1),
        ];
        let index = Index::new(
            records,
            &[(10, 11), (11, 10), (12, 99), (13, 1), (13, 1), (2, 1)],
        );
        for ordinal in [2, 3, 4, 5, 10, 11, 12, 13, 99] {
            assert_eq!(index.resolve(ordinal, None), None);
        }
        assert_eq!(index.resolve(1, None), Some("Good"));
    }
}
