//! Programmatic fixtures: no system file is committed.

use super::*;

#[derive(Clone)]
pub(crate) enum Key {
    Id(u32),
    Name(&'static str),
}

pub(crate) struct Res {
    pub ty: Key,
    pub name: Key,
    pub lang: u32,
    pub data: Vec<u8>,
}

pub(crate) const RSRC_RVA: u32 = 0x1000;

fn same(left: &Key, right: &Key) -> bool {
    match (left, right) {
        (Key::Id(a), Key::Id(b)) => a == b,
        (Key::Name(a), Key::Name(b)) => a == b,
        _ => false,
    }
}

fn put32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

pub(crate) fn wide(text: &str) -> Vec<u8> {
    text.encode_utf16().flat_map(u16::to_le_bytes).collect()
}

/// A `.rsrc` section image for the items, laid out at `rva`.
pub(crate) fn rsrc(rva: u32, items: &[Res]) -> Vec<u8> {
    // type -> name -> [(lang, item)]
    let mut types: Vec<(Key, Vec<(Key, Vec<(u32, usize)>)>)> = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let ty = match types.iter_mut().position(|(key, _)| same(key, &item.ty)) {
            Some(at) => at,
            None => {
                types.push((item.ty.clone(), Vec::new()));
                types.len() - 1
            }
        };
        let names = &mut types[ty].1;
        let name = match names.iter_mut().position(|(key, _)| same(key, &item.name)) {
            Some(at) => at,
            None => {
                names.push((item.name.clone(), Vec::new()));
                names.len() - 1
            }
        };
        names[name].1.push((item.lang, index));
    }
    let mut cursor = 16 + 8 * types.len();
    let mut type_dirs = Vec::new();
    for (_, names) in &types {
        type_dirs.push(cursor);
        cursor += 16 + 8 * names.len();
    }
    let mut name_dirs = Vec::new();
    for (_, names) in &types {
        for (_, langs) in names {
            name_dirs.push(cursor);
            cursor += 16 + 8 * langs.len();
        }
    }
    let data_entries = cursor;
    cursor += 16 * items.len();
    // Strings.
    let mut strings = Vec::new();
    let mut string_offsets = std::collections::HashMap::new();
    let mut add_string = |key: &Key, strings: &mut Vec<u8>| {
        if let Key::Name(name) = key
            && !string_offsets.contains_key(name)
        {
            string_offsets.insert(*name, cursor + strings.len());
            let units = wide(name);
            strings.extend_from_slice(&((units.len() / 2) as u16).to_le_bytes());
            strings.extend_from_slice(&units);
        }
    };
    for (ty, names) in &types {
        add_string(ty, &mut strings);
        for (name, _) in names {
            add_string(name, &mut strings);
        }
    }
    cursor += strings.len();
    cursor = (cursor + 3) & !3;
    let mut blobs = Vec::new();
    for item in items {
        blobs.push(cursor);
        cursor += item.data.len();
        cursor = (cursor + 3) & !3;
    }
    let mut out = vec![0; cursor];
    let key_value = |key: &Key| match key {
        Key::Id(id) => *id,
        Key::Name(name) => 0x8000_0000 | string_offsets[name] as u32,
    };
    let header = |out: &mut Vec<u8>, at: usize, keys: &[&Key]| {
        let named = keys
            .iter()
            .filter(|key| matches!(key, Key::Name(_)))
            .count();
        put16(out, at + 12, named as u16);
        put16(out, at + 14, (keys.len() - named) as u16);
    };
    let type_keys: Vec<&Key> = types.iter().map(|(key, _)| key).collect();
    header(&mut out, 0, &type_keys);
    let mut name_index = 0;
    for (type_index, (ty, names)) in types.iter().enumerate() {
        put32(&mut out, 16 + type_index * 8, key_value(ty));
        put32(
            &mut out,
            20 + type_index * 8,
            0x8000_0000 | type_dirs[type_index] as u32,
        );
        let at = type_dirs[type_index];
        let keys: Vec<&Key> = names.iter().map(|(key, _)| key).collect();
        header(&mut out, at, &keys);
        for (index, (name, langs)) in names.iter().enumerate() {
            put32(&mut out, at + 16 + index * 8, key_value(name));
            put32(
                &mut out,
                at + 20 + index * 8,
                0x8000_0000 | name_dirs[name_index] as u32,
            );
            let lang_at = name_dirs[name_index];
            let ids: Vec<Key> = langs.iter().map(|(lang, _)| Key::Id(*lang)).collect();
            header(&mut out, lang_at, &ids.iter().collect::<Vec<_>>());
            for (slot, (lang, item)) in langs.iter().enumerate() {
                put32(&mut out, lang_at + 16 + slot * 8, *lang);
                let entry = data_entries + item * 16;
                put32(&mut out, lang_at + 20 + slot * 8, entry as u32);
                put32(&mut out, entry, rva + blobs[*item] as u32);
                put32(&mut out, entry + 4, items[*item].data.len() as u32);
                put32(&mut out, entry + 8, 1200);
            }
            name_index += 1;
        }
    }
    let strings_at = data_entries + 16 * items.len();
    out[strings_at..strings_at + strings.len()].copy_from_slice(&strings);
    for (item, at) in items.iter().zip(&blobs) {
        out[*at..*at + item.data.len()].copy_from_slice(&item.data);
    }
    out
}

/// A PE32 image whose only section is `.rsrc` holding `section` (and an
/// optional `.text` section with code). `raw_size_override` declares a raw
/// size other than the bytes present.
pub(crate) fn pe(section: &[u8], with_code: bool, raw_size_override: Option<u32>) -> Vec<u8> {
    let sections = if with_code { 2 } else { 1 };
    let mut out = vec![0; 0x200];
    out[..2].copy_from_slice(b"MZ");
    put32(&mut out, 0x3c, 0x40);
    out[0x40..0x44].copy_from_slice(b"PE\0\0");
    put16(&mut out, 0x44, 0x14c);
    put16(&mut out, 0x46, sections);
    put16(&mut out, 0x54, 0xe0);
    put16(&mut out, 0x56, 0x2102);
    let optional = 0x58;
    put16(&mut out, optional, 0x10b);
    put32(&mut out, optional + 16, if with_code { 0x2000 } else { 0 });
    put32(&mut out, optional + 28, 0x1000_0000);
    put32(&mut out, optional + 32, 0x1000);
    put32(&mut out, optional + 36, 0x200);
    put32(&mut out, optional + 56, 0x4000);
    put32(&mut out, optional + 60, 0x200);
    put32(&mut out, optional + 92, 16);
    put32(&mut out, optional + 96 + 16, RSRC_RVA);
    put32(&mut out, optional + 96 + 20, section.len() as u32);
    let table = optional + 0xe0;
    out[table..table + 5].copy_from_slice(b".rsrc");
    put32(&mut out, table + 8, section.len() as u32);
    put32(&mut out, table + 12, RSRC_RVA);
    put32(
        &mut out,
        table + 16,
        raw_size_override.unwrap_or(section.len() as u32),
    );
    put32(&mut out, table + 20, 0x200);
    put32(&mut out, table + 36, 0x4000_0040);
    let code_at = 0x200 + section.len().next_multiple_of(0x200);
    if with_code {
        let at = table + 40;
        out[at..at + 5].copy_from_slice(b".text");
        put32(&mut out, at + 8, 1);
        put32(&mut out, at + 12, 0x2000);
        put32(&mut out, at + 16, 0x200);
        put32(&mut out, at + 20, code_at as u32);
        put32(&mut out, at + 36, 0x6000_0020);
    }
    out.extend_from_slice(section);
    if with_code {
        out.resize(code_at, 0);
        out.push(0xc3);
        out.resize(code_at + 0x200, 0);
    }
    out
}

pub(crate) fn string_block(strings: &[(usize, &str)]) -> Vec<u8> {
    let mut out = Vec::new();
    for index in 0..16 {
        match strings.iter().find(|(at, _)| *at == index) {
            Some((_, text)) => {
                let units = wide(text);
                out.extend_from_slice(&((units.len() / 2) as u16).to_le_bytes());
                out.extend_from_slice(&units);
            }
            None => out.extend_from_slice(&[0, 0]),
        }
    }
    out
}

pub(crate) fn mui_block(file_type: u32, checksum: u8, ids: &[u32], language: &str) -> Vec<u8> {
    let mut out = vec![0; 0x84];
    put32(&mut out, 0, 0xfecd_fecd);
    put32(&mut out, 8, 0x10000);
    put32(&mut out, 0x10, file_type);
    out[0x1c..0x2c].fill(checksum ^ 0x55);
    out[0x2c..0x3c].fill(checksum);
    let id_at = out.len();
    for id in ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    put32(&mut out, 0x5c, id_at as u32);
    put32(&mut out, 0x60, (ids.len() * 4) as u32);
    let lang_at = out.len();
    out.extend_from_slice(&wide(language));
    out.extend_from_slice(&[0, 0, 0, 0]);
    put32(&mut out, 0x74, lang_at as u32);
    let lang_size = (out.len() - lang_at) as u32;
    put32(&mut out, 0x78, lang_size);
    let size = out.len() as u32;
    put32(&mut out, 4, size);
    out
}

pub(crate) fn message_block(messages: &[(u32, &str)]) -> Vec<u8> {
    let low = messages[0].0;
    let high = messages.last().unwrap().0;
    let mut out = Vec::new();
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&low.to_le_bytes());
    out.extend_from_slice(&high.to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes());
    for (index, (_, text)) in messages.iter().enumerate() {
        let mut body = if index % 2 == 0 {
            wide(text)
        } else {
            text.as_bytes().to_vec()
        };
        body.extend_from_slice(&[0, 0]);
        while body.len() % 4 != 0 {
            body.push(0);
        }
        out.extend_from_slice(&((body.len() + 4) as u16).to_le_bytes());
        out.extend_from_slice(&(if index % 2 == 0 { 1u16 } else { 0 }).to_le_bytes());
        out.extend_from_slice(&body);
    }
    out
}

fn version_block() -> Vec<u8> {
    fn node(key: &str, kind: u16, value: &[u8], value_len: u16, children: &[Vec<u8>]) -> Vec<u8> {
        let mut out = vec![0; 6];
        out.extend_from_slice(&wide(key));
        out.extend_from_slice(&[0, 0]);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
        out.extend_from_slice(value);
        for child in children {
            while !out.len().is_multiple_of(4) {
                out.push(0);
            }
            out.extend_from_slice(child);
        }
        let len = out.len() as u16;
        out[0..2].copy_from_slice(&len.to_le_bytes());
        out[2..4].copy_from_slice(&value_len.to_le_bytes());
        out[4..6].copy_from_slice(&kind.to_le_bytes());
        out
    }
    let mut fixed = vec![0; 52];
    put32(&mut fixed, 0, 0xfeef_04bd);
    put32(&mut fixed, 4, 0x10000);
    put32(&mut fixed, 8, 0x000a_0000);
    put32(&mut fixed, 12, 0x4a61_0001);
    let mut value = wide("Test Product");
    value.extend_from_slice(&[0, 0]);
    let string = node("ProductName", 1, &value, 13, &[]);
    let table = node("040904b0", 1, &[], 0, &[string]);
    let info = node("StringFileInfo", 1, &[], 0, &[table]);
    let translation = node("Translation", 0, &[0x09, 0x04, 0xb0, 0x04], 4, &[]);
    let var = node("VarFileInfo", 1, &[], 0, &[translation]);
    node("VS_VERSION_INFO", 0, &fixed, 52, &[info, var])
}

pub(crate) fn dialog_block() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0xffffu16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // help
    out.extend_from_slice(&0u32.to_le_bytes()); // ex style
    out.extend_from_slice(&0x80c8_0040u32.to_le_bytes()); // style with DS_SETFONT
    out.extend_from_slice(&1u16.to_le_bytes()); // items
    for value in [0i16, 0, 200, 100] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&[0, 0, 0, 0]); // menu, class
    out.extend_from_slice(&wide("Find"));
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&400u16.to_le_bytes());
    out.extend_from_slice(&[0, 1]);
    out.extend_from_slice(&wide("MS Shell Dlg"));
    out.extend_from_slice(&[0, 0]);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0x5001_0000u32.to_le_bytes());
    for value in [10i16, 10, 50, 14] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&1u32.to_le_bytes()); // IDOK
    out.extend_from_slice(&[0xff, 0xff, 0x80, 0x00]);
    out.extend_from_slice(&wide("OK"));
    out.extend_from_slice(&[0, 0, 0, 0]);
    out
}

pub(crate) fn menu_block() -> Vec<u8> {
    let mut out = vec![0, 0, 0, 0];
    out.extend_from_slice(&0x90u16.to_le_bytes()); // MF_POPUP | MF_END
    out.extend_from_slice(&wide("&File"));
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&40001u16.to_le_bytes());
    out.extend_from_slice(&wide("&Open"));
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&0x80u16.to_le_bytes());
    out.extend_from_slice(&40002u16.to_le_bytes());
    out.extend_from_slice(&wide("E&xit"));
    out.extend_from_slice(&[0, 0]);
    out
}

fn sample_items() -> Vec<Res> {
    vec![
        Res {
            ty: Key::Id(RT_STRING),
            name: Key::Id(2),
            lang: 1033,
            data: string_block(&[(0, "sixteen"), (5, "twenty-one")]),
        },
        Res {
            ty: Key::Id(RT_MESSAGETABLE),
            name: Key::Id(1),
            lang: 1033,
            data: message_block(&[(0x100, "first"), (0x101, "second"), (0x102, "third")]),
        },
        Res {
            ty: Key::Id(RT_VERSION),
            name: Key::Id(1),
            lang: 1033,
            data: version_block(),
        },
        Res {
            ty: Key::Id(RT_DIALOG),
            name: Key::Id(100),
            lang: 1033,
            data: dialog_block(),
        },
        Res {
            ty: Key::Id(RT_MENU),
            name: Key::Name("MAINMENU"),
            lang: 1033,
            data: menu_block(),
        },
        Res {
            ty: Key::Id(RT_MANIFEST),
            name: Key::Id(1),
            lang: 1033,
            data: b"\xef\xbb\xbf<assembly/>".to_vec(),
        },
        Res {
            ty: Key::Name("TYPELIB"),
            name: Key::Id(1),
            lang: 0,
            data: b"MSFT\x02\x00\x01\x00".to_vec(),
        },
        Res {
            ty: Key::Id(RT_RCDATA),
            name: Key::Id(7),
            lang: 0,
            data: b"abc".to_vec(),
        },
        Res {
            ty: Key::Name("MUI"),
            name: Key::Id(1),
            lang: 1033,
            data: mui_block(0x12, 0xaa, &[4, 5, 6, 16], "en-US"),
        },
    ]
}

fn reader(bytes: &[u8]) -> ResourceReader<Bytes<'_>> {
    ResourceReader::from_source(Bytes(bytes), Limits::default()).unwrap()
}

fn decode_all(reader: &mut ResourceReader<Bytes<'_>>) -> Vec<Decoded> {
    let entries = reader.tree.entries.clone();
    entries
        .iter()
        .map(|entry| reader.decode(entry, &DecodeOptions::default()))
        .collect()
}

#[test]
fn decodes_every_common_type() {
    let image = pe(&rsrc(RSRC_RVA, &sample_items()), false, None);
    let mut reader = reader(&image);
    assert_eq!(
        reader.tree.state,
        State::Complete,
        "{:?}",
        reader.tree.diagnostics
    );
    assert_eq!(reader.tree.entries.len(), 9);
    let summary = reader.tree.image.as_ref().unwrap();
    assert_eq!(summary.code, CodePresence::ResourceOnly);
    assert!(summary.dll);
    let decoded = decode_all(&mut reader);
    let Decoded::StringTable(strings) = &decoded[0] else {
        panic!("{:?}", decoded[0]);
    };
    assert_eq!(strings.first_id, 16);
    assert_eq!(strings.strings[0].id, 16);
    assert_eq!(strings.strings[0].text, "sixteen");
    assert_eq!(strings.strings[1].id, 21);
    let Decoded::MessageTable(messages) = &decoded[1] else {
        panic!("{:?}", decoded[1]);
    };
    let texts: Vec<_> = messages
        .messages
        .iter()
        .map(|m| (m.id, m.encoding, m.text.as_str()))
        .collect();
    assert_eq!(
        texts,
        [
            (0x100, "unicode", "first"),
            (0x101, "ansi", "second"),
            (0x102, "unicode", "third")
        ]
    );
    let Decoded::Version(version) = &decoded[2] else {
        panic!("{:?}", decoded[2]);
    };
    let fixed = version.fixed.as_ref().unwrap();
    assert!(fixed.signature_valid);
    assert_eq!(fixed.file_version, "10.0.19041.1");
    assert_eq!(version.strings[0].key, "ProductName");
    assert_eq!(version.strings[0].value, "Test Product");
    assert_eq!(version.strings[0].table, "040904b0");
    assert_eq!(version.vars[0].values, [(0x409, 0x4b0)]);
    let Decoded::Dialog(dialog) = &decoded[3] else {
        panic!("{:?}", decoded[3]);
    };
    assert!(dialog.extended);
    assert_eq!(dialog.title, "Find");
    assert_eq!(dialog.font.as_deref(), Some("MS Shell Dlg"));
    assert_eq!(dialog.controls.len(), 1);
    assert_eq!(dialog.controls[0].id, 1);
    assert_eq!(dialog.controls[0].class.as_deref(), Some("Button"));
    assert_eq!(
        dialog.controls[0].text,
        Some(decode::NameOrOrdinal::Text("OK".into()))
    );
    let Decoded::Menu(menu) = &decoded[4] else {
        panic!("{:?}", decoded[4]);
    };
    let items: Vec<_> = menu
        .items
        .iter()
        .map(|item| (item.depth, item.id, item.text.as_str()))
        .collect();
    assert_eq!(
        items,
        [
            (0, None, "&File"),
            (1, Some(40001), "&Open"),
            (1, Some(40002), "E&xit")
        ]
    );
    let Decoded::Manifest(manifest) = &decoded[5] else {
        panic!();
    };
    assert_eq!(manifest.text, "<assembly/>");
    let Decoded::TypeLib(typelib) = &decoded[6] else {
        panic!();
    };
    assert_eq!(typelib.signature, Some("MSFT"));
    let Decoded::Raw(raw) = &decoded[7] else {
        panic!();
    };
    assert_eq!(
        raw.sha256,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let Decoded::Mui(mui) = &decoded[8] else {
        panic!("{:?}", decoded[8]);
    };
    assert_eq!(mui.file_type_name, Some("language_specific_mui"));
    assert_eq!(mui.main_id_types, [4, 5, 6, 16]);
    assert_eq!(mui.language.as_deref(), Some("en-US"));
    assert_eq!(mui.checksum, "aa".repeat(16));
    assert_eq!(reader.tree.counts()["RT_STRING"], 1);
    assert_eq!(reader.tree.counts()["MUI"], 1);
}

#[test]
fn code_presence_distinguishes_code_from_resource_only() {
    let section = rsrc(RSRC_RVA, &sample_items());
    let with_code = pe(&section, true, None);
    let reader_code = reader(&with_code);
    assert_eq!(
        reader_code.tree.image.as_ref().unwrap().code,
        CodePresence::HasCode
    );
    assert_eq!(reader_code.tree.entries.len(), 9);
    let mut no_resources = pe(&section, false, None);
    put32(&mut no_resources, 0x58 + 96 + 16, 0);
    put32(&mut no_resources, 0x58 + 96 + 20, 0);
    let tree = reader(&no_resources).tree;
    assert_eq!(tree.state, State::NotPresent);
    assert_eq!(tree.image.unwrap().code, CodePresence::NoCode);
}

#[test]
fn not_pe_is_unsupported() {
    let tree = reader(b"\x7fELF not a pe").tree;
    assert_eq!(tree.state, State::Unsupported);
    let tree = reader(b"").tree;
    assert_eq!(tree.state, State::Unsupported);
}

/// One type, one name, one language, with its data entry; offsets fixed so
/// tests can corrupt them.
fn tiny() -> Vec<u8> {
    rsrc(
        RSRC_RVA,
        &[Res {
            ty: Key::Id(RT_STRING),
            name: Key::Id(1),
            lang: 1033,
            data: string_block(&[(0, "zero")]),
        }],
    )
}
// Layout of `tiny`: root 0..24, type dir 24..48, name dir 48..72, data
// entry 72..88, data 88...
const TYPE_TARGET: usize = 20;
const NAME_TARGET: usize = 24 + 20;
const LANG_TARGET: usize = 48 + 20;
const DATA_ENTRY: usize = 72;

#[test]
fn tiny_layout_is_as_the_hostile_tests_assume() {
    let section = tiny();
    assert_eq!(u32_at(&section, TYPE_TARGET), Some(0x8000_0018));
    assert_eq!(u32_at(&section, NAME_TARGET), Some(0x8000_0030));
    assert_eq!(u32_at(&section, LANG_TARGET), Some(DATA_ENTRY as u32));
    let image = pe(&section, false, None);
    let tree = reader(&image).tree;
    assert_eq!(tree.state, State::Complete);
}

#[test]
fn hostile_cycle_back_to_root_is_refused() {
    let mut section = tiny();
    put32(&mut section, NAME_TARGET, 0x8000_0000);
    let image = pe(&section, false, None);
    let tree = reader(&image).tree;
    assert_eq!(tree.state, State::Partial);
    assert!(tree.entries.is_empty());
    assert!(
        tree.diagnostics.iter().any(|d| d.contains("cycle")),
        "{:?}",
        tree.diagnostics
    );
    let mut section = tiny();
    put32(&mut section, NAME_TARGET, 0x8000_0018);
    let image = pe(&section, false, None);
    let tree = reader(&image).tree;
    assert!(tree.diagnostics.iter().any(|d| d.contains("cycle")));
    assert!(tree.entries.is_empty());
}

#[test]
fn hostile_fourth_level_is_refused() {
    let mut section = tiny();
    put32(&mut section, LANG_TARGET, 0x8000_0030);
    let image = pe(&section, false, None);
    let tree = reader(&image).tree;
    assert_ne!(tree.state, State::Complete);
    assert!(tree.diagnostics.iter().any(|d| d.contains("fourth")));
}

#[test]
fn hostile_data_entry_on_level_one_is_skipped() {
    let mut section = tiny();
    put32(&mut section, TYPE_TARGET, DATA_ENTRY as u32);
    let image = pe(&section, false, None);
    let tree = reader(&image).tree;
    assert!(tree.entries.is_empty());
    assert!(tree.diagnostics.iter().any(|d| d.contains("level 1")));
}

#[test]
fn hostile_out_of_range_rva_and_huge_size() {
    let mut section = tiny();
    put32(&mut section, DATA_ENTRY, 0x7fff_0000);
    let image = pe(&section, false, None);
    let mut reader1 = reader(&image);
    assert_eq!(reader1.tree.state, State::Partial);
    let entry = reader1.tree.entries[0].clone();
    assert_eq!(entry.data, DataState::OutOfRange);
    assert!(matches!(
        reader1.decode(&entry, &DecodeOptions::default()),
        Decoded::Unreadable { .. }
    ));
    let mut section = tiny();
    put32(&mut section, DATA_ENTRY + 4, u32::MAX);
    let image = pe(&section, false, None);
    let mut reader2 = reader(&image);
    let entry = reader2.tree.entries[0].clone();
    assert_eq!(entry.data, DataState::Truncated);
    assert!(matches!(
        reader2.decode(&entry, &DecodeOptions::default()),
        Decoded::Unreadable { .. }
    ));
    let mut section = tiny();
    put32(&mut section, DATA_ENTRY, u32::MAX);
    let image = pe(&section, false, None);
    assert_eq!(reader(&image).tree.entries[0].data, DataState::OutOfRange);
}

#[test]
fn hostile_counts_that_overflow_are_truncated() {
    let mut section = tiny();
    put16(&mut section, 12, 0xffff);
    put16(&mut section, 14, 0xffff);
    let image = pe(&section, false, None);
    let tree = reader(&image).tree;
    assert_eq!(tree.state, State::Partial);
    assert!(
        tree.diagnostics
            .iter()
            .any(|d| d.contains("131070 entries"))
    );
    // The work stays within the section's room.
    assert!(tree.work <= (section.len() / 8) as u64 * 3);
}

#[test]
fn hostile_work_budget_and_entry_cap() {
    let items: Vec<Res> = (1..=40)
        .map(|id| Res {
            ty: Key::Id(RT_RCDATA),
            name: Key::Id(id),
            lang: 0,
            data: vec![1],
        })
        .collect();
    let image = pe(&rsrc(RSRC_RVA, &items), false, None);
    let limits = Limits {
        max_work: 10,
        ..Limits::default()
    };
    let tree = ResourceReader::from_source(Bytes(&image), limits)
        .unwrap()
        .tree;
    assert_eq!(tree.state, State::Partial);
    assert!(tree.work <= 10);
    let limits = Limits {
        max_entries: 5,
        ..Limits::default()
    };
    let tree = ResourceReader::from_source(Bytes(&image), limits)
        .unwrap()
        .tree;
    assert_eq!(tree.entries.len(), 5);
    assert_eq!(tree.state, State::Partial);
}

#[test]
fn hostile_overlapping_and_shared_entries() {
    let items = vec![
        Res {
            ty: Key::Id(RT_RCDATA),
            name: Key::Id(1),
            lang: 0,
            data: vec![1; 8],
        },
        Res {
            ty: Key::Id(RT_RCDATA),
            name: Key::Id(2),
            lang: 0,
            data: vec![2; 8],
        },
        Res {
            ty: Key::Id(RT_STRING),
            name: Key::Id(1),
            lang: 0,
            data: string_block(&[]),
        },
    ];
    let mut section = rsrc(RSRC_RVA, &items);
    // Make the second data entry point at the first's bytes.
    let root = 16 + 2 * 8;
    let rcdata_dir = root;
    let first_name_dir = rcdata_dir + 16 + 2 * 8 + 16 + 8;
    let entries = first_name_dir + 3 * (16 + 8);
    let first_rva = u32_at(&section, entries).unwrap();
    put32(&mut section, entries + 16, first_rva + 4);
    let image = pe(&section, false, None);
    let tree = reader(&image).tree;
    assert_eq!(tree.entries.len(), 3);
    assert!(
        tree.diagnostics.iter().any(|d| d.contains("overlap")),
        "{:?}",
        tree.diagnostics
    );
    // Two types sharing one name directory: the second is refused.
    let mut section = rsrc(RSRC_RVA, &items);
    let first = u32_at(&section, 20).unwrap();
    put32(&mut section, 28, first);
    let image = pe(&section, false, None);
    let tree = reader(&image).tree;
    assert_eq!(tree.state, State::Partial);
    assert!(
        tree.diagnostics
            .iter()
            .any(|d| d.contains("more than once"))
    );
}

#[test]
fn hostile_truncated_section() {
    let section = rsrc(RSRC_RVA, &sample_items());
    let image = pe(&section, false, Some(section.len() as u32 * 4));
    // Cut the file inside the section.
    let cut = &image[..0x200 + section.len() / 2];
    let mut reader = reader(cut);
    assert_ne!(reader.tree.state, State::Complete);
    assert!(
        reader
            .tree
            .diagnostics
            .iter()
            .any(|d| d.contains("past the end of the file") || d.contains("truncated")),
        "{:?}",
        reader.tree.diagnostics
    );
    decode_all(&mut reader);
    // Headers only.
    let tree = super::tests::reader(&image[..0x100]).tree;
    assert_eq!(tree.state, State::Failed);
}

#[test]
fn hostile_decoders_on_garbage_do_not_panic() {
    let entries: Vec<ResourceEntry> = [
        ResKey::Id(RT_STRING),
        ResKey::Id(RT_MESSAGETABLE),
        ResKey::Id(RT_VERSION),
        ResKey::Id(RT_DIALOG),
        ResKey::Id(RT_MENU),
        ResKey::Id(RT_ICON),
        ResKey::Id(RT_BITMAP),
        ResKey::Id(RT_GROUP_ICON),
        ResKey::Id(RT_MANIFEST),
        ResKey::Name("MUI".into()),
        ResKey::Name("TYPELIB".into()),
        ResKey::Id(99),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, type_key)| ResourceEntry {
        index,
        type_name: type_key.id().and_then(type_name),
        type_key,
        name: ResKey::Id(1),
        language: ResKey::Id(0),
        data_entry_offset: 0,
        data_rva: 0,
        size: 0,
        codepage: 0,
        file_offset: None,
        data: DataState::Mapped,
    })
    .collect();
    let mut seed = 0x1234_5678_u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let options = DecodeOptions {
        max_items: 8,
        hex_window: Some((3, 10)),
        ..DecodeOptions::default()
    };
    let samples = [
        message_block(&[(1, "a"), (2, "b")]),
        version_block(),
        dialog_block(),
        menu_block(),
        mui_block(0x11, 1, &[6], "de-DE"),
        string_block(&[(3, "x")]),
    ];
    for round in 0..3000 {
        let mut bytes = samples[round % samples.len()].clone();
        let len = bytes.len();
        for _ in 0..1 + next() % 6 {
            let at = next() as usize % len;
            bytes[at] = next() as u8;
        }
        if next() % 4 == 0 {
            bytes.truncate(next() as usize % len);
        }
        for entry in &entries {
            let _ = decode(entry, &bytes, &options);
        }
    }
    // Hostile message table: a huge ID range with zero-length entries.
    let mut table = vec![0; 16];
    put32(&mut table, 0, 1);
    put32(&mut table, 8, u32::MAX);
    put32(&mut table, 12, 0);
    let Decoded::MessageTable(messages) = decode(&entries[1], &table, &options) else {
        panic!();
    };
    assert!(messages.status.partial);
}

#[test]
fn hostile_mutated_trees_do_not_panic() {
    let section = rsrc(RSRC_RVA, &sample_items());
    let mut seed = 0xdead_beef_u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    for _ in 0..1500 {
        let mut mutated = section.clone();
        for _ in 0..1 + next() % 8 {
            // Bias mutations to the directory structure at the front.
            let span = if next() % 2 == 0 { 256 } else { mutated.len() };
            let at = next() as usize % span.min(mutated.len());
            mutated[at] = next() as u8;
        }
        let image = pe(&mutated, false, None);
        let mut reader = reader(&image);
        decode_all(&mut reader);
        assert!(reader.tree.entries.len() <= section.len() / 8);
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let directory =
        std::env::temp_dir().join(format!("zword-pe-resources-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(directory.join("en-US")).unwrap();
    directory
}

fn base_and_mui(directory: &Path, base_checksum: u8, mui_checksum: u8) -> (PathBuf, PathBuf) {
    let base = pe(
        &rsrc(
            RSRC_RVA,
            &[
                Res {
                    ty: Key::Name("MUI"),
                    name: Key::Id(1),
                    lang: 1033,
                    data: mui_block(0x11, base_checksum, &[6], ""),
                },
                Res {
                    ty: Key::Id(RT_STRING),
                    name: Key::Id(4),
                    lang: 1033,
                    data: string_block(&[(15, "only in base")]),
                },
            ],
        ),
        true,
        None,
    );
    let mui = pe(
        &rsrc(
            RSRC_RVA,
            &[
                Res {
                    ty: Key::Name("MUI"),
                    name: Key::Id(1),
                    lang: 1033,
                    data: mui_block(0x12, mui_checksum, &[6], "en-US"),
                },
                Res {
                    ty: Key::Id(RT_STRING),
                    name: Key::Id(2),
                    lang: 1033,
                    data: string_block(&[(1, "Untitled")]),
                },
                Res {
                    ty: Key::Id(RT_MESSAGETABLE),
                    name: Key::Id(1),
                    lang: 1033,
                    data: message_block(&[(0xc000_0001, "failure")]),
                },
            ],
        ),
        false,
        None,
    );
    let base_path = directory.join("app.exe");
    let mui_path = directory.join("en-US").join("app.exe.mui");
    std::fs::write(&base_path, base).unwrap();
    std::fs::write(&mui_path, mui).unwrap();
    (base_path, mui_path)
}

#[test]
fn mui_linkage_resolves_across_the_pair() {
    let directory = temp_dir("match");
    let (base, mui) = base_and_mui(&directory, 7, 7);
    let candidates = mui_candidates(&base, None);
    assert_eq!(candidates, std::slice::from_ref(&mui));
    assert_eq!(
        mui_candidates(&base, Some("en-US")),
        std::slice::from_ref(&mui)
    );
    assert!(mui_candidates(&base, Some("de-DE")).is_empty());
    assert_eq!(code_presence(&mui), Some(CodePresence::ResourceOnly));
    assert_eq!(code_presence(&base), Some(CodePresence::HasCode));

    let found = resolve_resource_string(&base, &candidates, 17, None).unwrap();
    assert_eq!(found.state, ResolveState::Found);
    assert_eq!(found.text.as_deref(), Some("Untitled"));
    let source = found.source.unwrap();
    assert_eq!(source.path, mui.display().to_string());
    assert_eq!(source.name, ResKey::Id(2));
    assert_eq!(found.candidates[0].checksum_matches, Some(true));
    assert!(found.linkage.unwrap().starts_with("inferred MUI linkage"));

    let base_only = resolve_resource_string(&base, &candidates, 63, Some(1033)).unwrap();
    assert_eq!(base_only.state, ResolveState::Found);
    assert_eq!(base_only.text.as_deref(), Some("only in base"));
    assert_eq!(
        base_only.linkage.as_deref(),
        Some("observed in the base image")
    );

    let missing = resolve_resource_string(&base, &candidates, 18, None).unwrap();
    assert_eq!(missing.state, ResolveState::NotFound);
    assert!(missing.text.is_none());

    let wrong_language = resolve_resource_string(&base, &candidates, 17, Some(1031)).unwrap();
    assert_eq!(wrong_language.state, ResolveState::NotFound);

    let message =
        resolve_resource_text(&base, &candidates, TextTable::Message, 0xc000_0001, None).unwrap();
    assert_eq!(message.state, ResolveState::Found);
    assert_eq!(message.text.as_deref(), Some("failure"));
    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn report_reads_main_and_mui_from_open_files() {
    let directory = temp_dir("open-files");
    let (base, mui) = base_and_mui(&directory, 7, 7);
    let mut request = report::Request::new(directory.join("base-label"));
    let mui_label = directory.join("mui-label");
    request.mui = vec![directory.join("unused-option")];
    request.string_id = Some(17);
    let read_main = || File::open(&base).unwrap();
    let reply = report::report_from_files(
        &request,
        read_main(),
        vec![(mui_label.clone(), File::open(&mui).unwrap())],
    )
    .unwrap();
    assert_eq!(reply.state, State::Complete);
    assert_eq!(reply.total_entries, 2);
    assert_eq!(reply.path, request.path.display().to_string());
    assert_eq!(
        reply.mui_candidates,
        Some(vec![mui_label.display().to_string()])
    );
    let resolution = reply.resolution.unwrap();
    assert_eq!(resolution.state, ResolveState::Found);
    assert_eq!(resolution.text.as_deref(), Some("Untitled"));
    assert_eq!(
        resolution.source.unwrap().path,
        mui_label.display().to_string()
    );
    assert_eq!(resolution.candidates[0].checksum_matches, Some(true));

    request.string_id = Some(63);
    let main_only = report::report_from_files(&request, read_main(), Vec::new()).unwrap();
    assert!(main_only.mui_candidates.is_none());
    let resolution = main_only.resolution.unwrap();
    assert_eq!(resolution.state, ResolveState::Found);
    assert_eq!(resolution.text.as_deref(), Some("only in base"));
    assert_eq!(
        resolution.source.unwrap().path,
        request.path.display().to_string()
    );
    assert_eq!(
        resolution.linkage.as_deref(),
        Some("observed in the base image")
    );
    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn mui_linkage_reports_checksum_mismatch() {
    let directory = temp_dir("mismatch");
    let (base, mui) = base_and_mui(&directory, 7, 9);
    let resolution = resolve_resource_string(&base, &[mui], 17, None).unwrap();
    assert_eq!(resolution.state, ResolveState::ChecksumMismatch);
    assert_eq!(resolution.text.as_deref(), Some("Untitled"));
    assert_eq!(resolution.candidates[0].checksum_matches, Some(false));
    assert_eq!(
        resolution.candidates[0].service_checksum_matches,
        Some(false)
    );
    assert_eq!(resolution.base.checksum, Some("07".repeat(16)));
    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn resource_only_image_is_an_explicit_state_for_native_analysis() {
    let directory = temp_dir("native");
    let path = directory.join("en-US").join("app.dll.mui");
    std::fs::write(&path, pe(&rsrc(RSRC_RVA, &sample_items()), false, None)).unwrap();
    let image = crate::image::Image::open(&path).unwrap();
    assert!(image.resource_only());
    let discovery =
        crate::discovery::discover(&image, crate::discovery::DiscoveryLimits::default());
    assert_eq!(
        discovery.status,
        crate::discovery::DiscoveryStatus::Unsupported
    );
    assert_eq!(discovery.warnings, [RESOURCE_ONLY_MESSAGE]);
    let opened = crate::lookup::open_image(&path, |path| {
        Ok(crate::native_view::ImageSource::Native(path.to_owned()))
    })
    .unwrap();
    let crate::lookup::OpenedImage::Unsupported(message) = opened else {
        panic!("a resource-only image opened for analysis");
    };
    assert_eq!(message, RESOURCE_ONLY_MESSAGE);
    let info = crate::artifact::inspect(&path, 4).unwrap();
    assert_eq!(info.resource_only, Some(RESOURCE_ONLY_MESSAGE));
    // The same image with a code section is analysed as before.
    let code = directory.join("app.dll");
    std::fs::write(&code, pe(&rsrc(RSRC_RVA, &sample_items()), true, None)).unwrap();
    let image = crate::image::Image::open(&code).unwrap();
    assert!(!image.resource_only());
    assert!(
        crate::artifact::inspect(&code, 4)
            .unwrap()
            .resource_only
            .is_none()
    );
    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn res_key_parsing() {
    assert_eq!(ResKey::parse("string", true), ResKey::Id(RT_STRING));
    assert_eq!(
        ResKey::parse("RT_MESSAGETABLE", true),
        ResKey::Id(RT_MESSAGETABLE)
    );
    assert_eq!(ResKey::parse("0x10", true), ResKey::Id(16));
    assert_eq!(ResKey::parse("MUI", true), ResKey::Name("MUI".into()));
    assert_eq!(
        ResKey::parse("string", false),
        ResKey::Name("string".into())
    );
}
