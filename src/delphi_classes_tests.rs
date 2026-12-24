//! Tests of the Delphi class model on hand-made tables and code.

use super::*;

const BASE: u32 = 0x40_1000;
const VARIABLE: u32 = 0x50_0000;
/// Where the classes stand, what the table's own address is.
const PARENT: u32 = BASE + 0x100;
const CHILD: u32 = BASE + 0x200;
const SIBLING: u32 = BASE + 0x300;
const STRANGER: u32 = BASE + 0x400;
/// Cells that hold the address of each, as the parent links use.
const CELLS: u32 = BASE + 0x20;
/// Methods, all of `ret`.
const DRAW: u32 = BASE + 0x500;
const DRAW_CHILD: u32 = BASE + 0x510;
const DRAW_SIBLING: u32 = BASE + 0x520;
const ABSTRACT: u32 = BASE + 0x530;
const NUMBERED: u32 = BASE + 0x540;
const CLICK: u32 = BASE + 0x550;
/// The function under test, and more code.
const MAIN: u32 = BASE + 0x600;
const MORE: u32 = BASE + 0x700;
const NEW: u32 = BASE + 0x800;
const HELPER: u32 = BASE + 0x900;

struct Code(Vec<u8>);

impl Code {
    /// Four classes: a parent with the methods `Draw` and an abstract one, a
    /// child and a sibling that override `Draw`, and one unrelated to them.
    fn new() -> Self {
        let mut code = Self(vec![0; 0x1000]);
        for (index, class) in [PARENT, CHILD, SIBLING, STRANGER].into_iter().enumerate() {
            code.word(CELLS + 4 * index as u32, class);
        }
        for method in [DRAW, DRAW_CHILD, DRAW_SIBLING, ABSTRACT, NUMBERED, CLICK] {
            code.put(method, &[0xc3]);
        }
        code.class(PARENT, b"TParent", 8, None, &[DRAW, ABSTRACT, ABSTRACT]);
        let parent = Some(CELLS);
        code.class(
            CHILD,
            b"TChild",
            16,
            parent,
            &[DRAW_CHILD, ABSTRACT, ABSTRACT],
        );
        code.class(
            SIBLING,
            b"TSibling",
            16,
            parent,
            &[DRAW_SIBLING, CLICK, ABSTRACT],
        );
        code.class(STRANGER, b"TStranger", 8, None, &[DRAW]);
        code
    }

    fn put(&mut self, at: u32, bytes: &[u8]) {
        let at = (at - BASE) as usize;
        self.0[at..at + bytes.len()].copy_from_slice(bytes);
    }

    fn word(&mut self, at: u32, word: u32) {
        self.put(at, &word.to_le_bytes());
    }

    fn class(&mut self, class: u32, name: &[u8], size: u32, parent: Option<u32>, methods: &[u32]) {
        self.word(class - SELF_POINTER, class);
        let text = class + 4 * methods.len() as u32;
        self.word(class - 44, text);
        self.word(class - 40, size);
        self.word(class - 36, parent.unwrap_or(0));
        for (index, &method) in methods.iter().enumerate() {
            self.word(class + 4 * index as u32, method);
        }
        self.put(text, &[name.len() as u8]);
        self.put(text + 1, name);
    }

    /// Published fields: `(offset, cell of its class)`, one class each.
    fn fields(&mut self, class: u32, fields: &[(u32, u32)]) {
        let (table, classes) = (class + 0x30, class + 0x70);
        self.word(class - 56, table);
        self.put(table, &(fields.len() as u16).to_le_bytes());
        self.word(table + 2, classes);
        self.put(classes, &(fields.len() as u16).to_le_bytes());
        let mut at = table + 6;
        for (index, &(offset, cell)) in fields.iter().enumerate() {
            self.word(at, offset);
            self.put(at + 4, &(index as u16).to_le_bytes());
            self.put(at + 6, b"\x02Ok");
            self.word(classes + 2 + 4 * index as u32, cell);
            at += 9;
        }
    }

    fn call(&mut self, at: u32, target: u32) {
        self.put(at, &[0xe8]);
        self.word(at + 1, target.wrapping_sub(at + 5));
    }

    fn model(self, called: &[u32]) -> Model {
        self.model_keeping(called, &|_| 0)
    }

    fn model_keeping(self, called: &[u32], kept: &dyn Fn(u64) -> u8) -> Model {
        let memory = Memory {
            code: vec![(u64::from(BASE), self.0)],
            data: vec![(VARIABLE, 0x1000)],
        };
        let called: Vec<u64> = called.iter().map(|&at| u64::from(at)).collect();
        Model::of(&memory, Some(MAIN), &called, kept)
    }
}

/// `mov ecx, [eax]; call [ecx+slot]; ret` at `at`; the call's address.
fn call_method(code: &mut Code, at: u32, slot: u8) -> u64 {
    code.put(at, &[0x8b, 0x08, 0xff, 0x51, slot, 0xc3]);
    u64::from(at) + 2
}

/// `mov dl, 1; mov eax, [cell]; call NEW` at `at`, 12 bytes.
fn create(code: &mut Code, at: u32, cell: u32) -> u32 {
    code.put(at, &[0xb2, 1, 0xa1]);
    code.word(at + 3, cell);
    code.call(at + 7, NEW);
    at + 12
}

/// A constructor at `NEW`: `test dl, dl; je +8; add esp, -16; call HELPER;
/// push ebx; mov ebx, eax; mov eax, ebx; pop ebx; ret`.
fn constructor(code: &mut Code) {
    code.put(NEW, &[0x84, 0xd2, 0x74, 8, 0x83, 0xc4, 0xf0]);
    code.call(NEW + 7, HELPER);
    code.put(NEW + 12, &[0x53, 0x8b, 0xd8, 0x8b, 0xc3, 0x5b, 0xc3]);
    code.put(HELPER, &[0xc3]);
}

fn virtual_site(class: u32, offset: i32) -> Site {
    Site {
        class,
        slot: Slot::Virtual(offset),
    }
}

#[test]
fn class_tables_are_read() {
    let mut code = Code::new();
    code.fields(CHILD, &[(4, CELLS + 8), (8, CELLS + 12)]);
    // Published methods and those called by number.
    let (methods, dynamics) = (CHILD + 0x90, CHILD + 0xa0);
    code.word(CHILD - 52, methods);
    code.put(methods, &[1, 0, 12, 0]);
    code.word(methods + 4, CLICK);
    code.put(methods + 8, b"\x05Click");
    code.word(CHILD - 48, dynamics);
    code.put(dynamics, &[1, 0, 0x12, 0xb0]);
    code.word(dynamics + 4, NUMBERED);
    // A word that names itself, but no table.
    code.word(BASE + 0x980, BASE + 0x980 + SELF_POINTER);
    let classes = code.model(&[]).classes;
    assert_eq!(classes.by_address.len(), 4);
    let child = classes.get(CHILD).unwrap();
    assert_eq!((child.name.as_str(), child.size), ("TChild", 16));
    assert_eq!(child.parent, Some(PARENT));
    assert_eq!(child.fields, BTreeMap::from([(4, SIBLING), (8, STRANGER)]));
    assert_eq!(child.published, [(CLICK, "Click".to_owned())]);
    assert_eq!(child.dynamics, BTreeMap::from([(0xb012, NUMBERED)]));
    // The virtual methods end where the first other table starts.
    assert_eq!(
        child.virtuals,
        BTreeMap::from([(0, DRAW_CHILD), (4, ABSTRACT), (8, ABSTRACT)])
    );
    let methods = classes.methods();
    assert_eq!(methods[&DRAW_CHILD], CHILD);
    assert_eq!(
        classes.published_names(),
        BTreeMap::from([(CLICK, "TChild.Click".to_owned())])
    );
    for method in [DRAW, DRAW_SIBLING, NUMBERED, CLICK] {
        assert!(methods.contains_key(&method), "{method:x}");
    }
}

#[test]
fn a_call_reaches_the_overrides_below_the_declaration() {
    let classes = Code::new().model(&[]).classes;
    // Found as a child, but declared by the parent: the sibling's too.
    assert_eq!(
        classes.implementations(virtual_site(CHILD, 0)),
        BTreeSet::from([DRAW, DRAW_CHILD, DRAW_SIBLING])
    );
    assert_eq!(
        classes.implementations(virtual_site(STRANGER, 0)),
        BTreeSet::from([DRAW])
    );
    // The routine two slots share is no body of either.
    assert_eq!(
        classes.implementations(virtual_site(PARENT, 4)),
        BTreeSet::from([CLICK])
    );
}

#[test]
fn the_first_argument_of_a_method_is_an_object_of_its_class() {
    let mut code = Code::new();
    // mov eax, [eax+4]; then the call.
    code.put(DRAW_CHILD, &[0x8b, 0x40, 4]);
    let call = call_method(&mut code, DRAW_CHILD + 3, 0);
    code.fields(CHILD, &[(4, CELLS + 8)]);
    let model = code.model(&[]);
    assert_eq!(
        model.sites,
        HashMap::from([(call, virtual_site(SIBLING, 0))])
    );
}

#[test]
fn objects_are_followed_through_variables_and_calls() {
    let mut code = Code::new();
    constructor(&mut code);
    // Main: a new child in a variable; MORE(variable).
    let mut at = create(&mut code, MAIN, CELLS + 4);
    code.put(at, &[0xa3]);
    code.word(at + 1, VARIABLE);
    code.put(at + 5, &[0x33, 0xc0, 0xa1]);
    code.word(at + 8, VARIABLE);
    code.call(at + 12, MORE);
    at += 17;
    // MORE(something unknown) takes nothing back.
    code.put(at, &[0x8b, 0x06]);
    code.call(at + 2, MORE);
    code.put(at + 7, &[0xc3]);
    let call = call_method(&mut code, MORE, 0);
    let model = code.model(&[MORE, NEW, HELPER]);
    assert_eq!(model.sites, HashMap::from([(call, virtual_site(CHILD, 0))]));
}

/// The class of the object `MORE` gets from two calls, one with a new object
/// of each class.
fn joined(one: u32, other: u32) -> Option<Site> {
    let mut code = Code::new();
    constructor(&mut code);
    let mut at = MAIN;
    for cell in [one, other] {
        at = create(&mut code, at, cell);
        code.call(at, MORE);
        at += 5;
    }
    code.put(at, &[0xc3]);
    let call = call_method(&mut code, MORE, 0);
    code.model(&[MORE, NEW, HELPER]).sites.get(&call).copied()
}

#[test]
fn objects_of_two_classes_have_the_nearest_common_one() {
    let [parent, child, sibling, stranger] = [CELLS, CELLS + 4, CELLS + 8, CELLS + 12];
    assert_eq!(joined(child, child), Some(virtual_site(CHILD, 0)));
    assert_eq!(joined(child, sibling), Some(virtual_site(PARENT, 0)));
    assert_eq!(joined(child, parent), Some(virtual_site(PARENT, 0)));
    assert_eq!(joined(child, stranger), None);
}

#[test]
fn a_cast_gives_its_class() {
    let mut code = Code::new();
    // mov edx, [cell]; mov eax, esi; call @AsClass; then the call.
    code.put(MAIN, &[0x8b, 0x15]);
    code.word(MAIN + 2, CELLS + 8);
    code.put(MAIN + 6, &[0x8b, 0xc6]);
    code.call(MAIN + 8, HELPER);
    let call = call_method(&mut code, MAIN + 13, 0);
    let cast = [
        0x85, 0xc0, 0x74, 9, 0x89, 0xc1, 0x8b, 0x09, 0x39, 0xd1, 0x74, 1, 0xcc, 0xc3,
    ];
    code.put(HELPER, &cast);
    let model = code.model(&[HELPER]);
    assert_eq!(
        model.sites,
        HashMap::from([(call, virtual_site(SIBLING, 0))])
    );
}

#[test]
fn a_method_is_called_by_number() {
    let mut code = Code::new();
    let dynamics = PARENT + 0xa0;
    code.word(PARENT - 48, dynamics);
    code.put(dynamics, &[1, 0, 0x12, 0xb0]);
    code.word(dynamics + 4, NUMBERED);
    // In a method of the child: mov si, 0xb012; call @CallDynaInst; ret.
    code.put(DRAW_CHILD, &[0x66, 0xbe, 0x12, 0xb0]);
    code.call(DRAW_CHILD + 4, HELPER);
    code.put(DRAW_CHILD + 9, &[0xc3]);
    code.put(HELPER, &[0x50, 0x51, 0x8b, 0x00]);
    code.call(HELPER + 4, MORE);
    code.put(HELPER + 9, &[0x59, 0x58, 0x74, 2, 0xff, 0xe6, 0xc3]);
    code.put(MORE, &[0xc3]);
    let model = code.model(&[HELPER, MORE]);
    let site = Site {
        class: CHILD,
        slot: Slot::Dynamic(0xb012),
    };
    assert_eq!(
        model.sites,
        HashMap::from([(u64::from(DRAW_CHILD) + 4, site)])
    );
    assert_eq!(
        model.classes.implementations(site),
        BTreeSet::from([NUMBERED])
    );
    assert_ne!(site.key(), virtual_site(CHILD, 0xb012).key());
}

#[test]
fn a_table_with_too_much_code_is_given_up() {
    let mut code = Code::new();
    code.put(MAIN, &[0xc3]);
    let memory = Memory {
        code: vec![(u64::from(BASE), code.0)],
        data: vec![],
    };
    let read = |mut budget| read_function(&memory, MAIN, MAIN + 1, &mut budget).is_some();
    assert!(read(1));
    assert!(!read(0));
}

#[test]
fn a_frame_slot_keeps_its_object() {
    // push ebp; mov ebp, esp; mov [ebp-4], eax; test edx, edx; je +7;
    // mov ecx, [esi]; mov [ebp-4], ecx; nop; nop; mov eax, [ebp-4]; the call.
    let mut code = Code::new();
    let start = [
        0x55, 0x8b, 0xec, 0x89, 0x45, 0xfc, 0x85, 0xd2, 0x74, 7, 0x8b, 0x0e, 0x89, 0x4d, 0xfc,
        0x90, 0x90, 0x8b, 0x45, 0xfc,
    ];
    code.word(CHILD, MORE);
    code.put(MORE, &start);
    let call = call_method(&mut code, MORE + 20, 0);
    let model = code.model(&[]);
    assert_eq!(model.sites, HashMap::from([(call, virtual_site(CHILD, 0))]));
}

/// The class of the object of the call at the end of `start`, code of a
/// method of the child behind its frame's prologue.
fn in_a_frame(start: &[u8]) -> Option<Site> {
    let mut code = Code::new();
    code.word(CHILD, MORE);
    code.put(MORE, &[0x55, 0x8b, 0xec]);
    code.put(MORE + 3, start);
    let call = call_method(&mut code, MORE + 3 + start.len() as u32, 0);
    code.model(&[]).sites.get(&call).copied()
}

#[test]
fn a_frame_slot_holds_what_was_written_last() {
    // test edx, edx; je L; mov [ebp-4], eax; L: mov eax, [ebp-4]
    let one_way = [0x85, 0xd2, 0x74, 3, 0x89, 0x45, 0xfc, 0x8b, 0x45, 0xfc];
    assert_eq!(in_a_frame(&one_way), Some(virtual_site(CHILD, 0)));
    // mov [ebp-4], eax; mov ecx, [esi]; mov [ebp-4], ecx; mov eax, [ebp-4]
    let written = [
        0x89, 0x45, 0xfc, 0x8b, 0x0e, 0x89, 0x4d, 0xfc, 0x8b, 0x45, 0xfc,
    ];
    assert_eq!(in_a_frame(&written), None);
}

#[test]
fn a_constructor_goes_on_with_an_object() {
    let mut code = Code::new();
    constructor(&mut code);
    // Behind @ClassCreate the constructor calls a method of the object.
    let call = call_method(&mut code, NEW + 12, 0);
    let end = create(&mut code, MAIN, CELLS + 4);
    code.put(end, &[0xc3]);
    let model = code.model(&[NEW, HELPER]);
    assert_eq!(model.sites, HashMap::from([(call, virtual_site(CHILD, 0))]));
}

#[test]
fn a_helper_may_hand_the_object_back() {
    let sites = |kept: u8| {
        let mut code = Code::new();
        code.call(DRAW_CHILD, HELPER);
        // mov eax, [esi]; ret: only `kept` can tell.
        code.put(HELPER, &[0x8b, 0x06, 0xc3]);
        call_method(&mut code, DRAW_CHILD + 5, 0);
        code.model_keeping(&[HELPER], &|_| kept).sites.len()
    };
    assert_eq!((sites(1), sites(0b110)), (1, 0));
}

#[test]
fn a_method_belongs_to_the_highest_class_that_has_it() {
    let mut code = Code::new();
    // The parent derives from the stranger, which stands behind it.
    code.word(PARENT - 36, CELLS + 12);
    for class in [PARENT, STRANGER] {
        code.word(class - 52, class + 0x90);
        code.put(class + 0x90, &[1, 0, 12, 0]);
        code.word(class + 0x94, CLICK);
        code.put(class + 0x98, b"\x05Click");
    }
    let call = call_method(&mut code, DRAW, 0);
    let model = code.model(&[]);
    assert_eq!(
        model.sites,
        HashMap::from([(call, virtual_site(STRANGER, 0))])
    );
    assert_eq!(model.classes.published_names()[&CLICK], "TStranger.Click");
}

#[test]
fn a_method_gets_the_objects_its_calls_pass() {
    let mut code = Code::new();
    // The child's method passes itself: mov edx, eax; then the call. The
    // sibling's calls a method of what it gets: mov eax, edx; then the call.
    code.put(DRAW_CHILD, &[0x8b, 0xd0]);
    call_method(&mut code, DRAW_CHILD + 2, 0);
    code.put(DRAW_SIBLING, &[0x8b, 0xc2]);
    let call = call_method(&mut code, DRAW_SIBLING + 2, 0);
    code.word(CHILD, DRAW_SIBLING);
    code.word(SIBLING, DRAW);
    code.word(CHILD + 4, DRAW_CHILD);
    let model = code.model(&[]);
    assert_eq!(model.sites.get(&call), Some(&virtual_site(CHILD, 0)));
}

/// Gives `class` an event field at `offset`, in the type info at `info`,
/// whose handler takes `params` parameters of the type `ty`. Its method
/// type is at `info + 0x100`, reached through the cell at `info + 0xf0`.
fn event_field(code: &mut Code, class: u32, info: u32, offset: u32, params: u8, ty: &[u8]) {
    let handler = info + 0x100;
    code.word(class - 60, info);
    // The class's name, its unit's name, then one property: its type, its
    // getter (a field at `offset`), and its name.
    code.put(info, &[7, 6]);
    code.put(info + 2, b"TChild");
    code.put(info + 18, &[1, b'U']);
    code.put(info + 20, &[1, 0]);
    // The property's type is a pointer to a cell that holds the method type.
    code.word(info + 0xf0, handler);
    code.word(info + 22, info + 0xf0);
    code.word(info + 26, 0xff00_0000 | offset);
    code.put(info + 48, &[1, b'E']);
    // The method type: a procedure of `params` parameters named `Sender`.
    code.put(handler, &[8, 7]);
    code.put(handler + 2, b"TNotify");
    code.put(handler + 9, &[0, params]);
    let mut at = handler + 11;
    for _ in 0..params {
        code.put(at, &[0, 6]);
        code.put(at + 2, b"Sender");
        code.put(at + 8, &[ty.len() as u8]);
        code.put(at + 9, ty);
        at += 9 + ty.len() as u32;
    }
}

/// `mov eax, [edx+offset+4]; call [edx+offset]; ret` at `MAIN`, the object in
/// EDX (`offset` 8): the call's address.
fn event_call(code: &mut Code, offset: u8) -> u64 {
    code.put(MAIN, &[0x8b, 0x42, offset + 4]);
    code.put(MAIN + 3, &[0xff, 0x52, offset]);
    code.put(MAIN + 6, &[0xc3]);
    u64::from(MAIN) + 3
}

#[test]
fn an_event_of_two_and_of_five_words_is_fixed_by_its_handler() {
    for (params, words) in [(1, 2), (4, 5)] {
        let mut code = Code::new();
        event_field(&mut code, CHILD, BASE + 0xb00, 8, params, b"Integer");
        let call = event_call(&mut code, 8);
        let model = code.model(&[]);
        assert_eq!(
            model.fixed.get(&call),
            Some(&Fixed {
                words,
                known_class: false,
                stdcall: false
            }),
            "{params} parameters"
        );
    }
}

#[test]
fn a_float_parameter_or_a_load_of_another_word_is_no_event() {
    let mut code = Code::new();
    event_field(&mut code, CHILD, BASE + 0xb00, 8, 1, b"Double");
    let call = event_call(&mut code, 8);
    assert!(!code.model(&[]).fixed.contains_key(&call));
    let mut code = Code::new();
    event_field(&mut code, CHILD, BASE + 0xb00, 8, 1, b"Integer");
    let call = event_call(&mut code, 8);
    code.put(MAIN, &[0x8b, 0x42, 0x08]);
    assert!(!code.model(&[]).fixed.contains_key(&call));
}

#[test]
fn classes_that_disagree_about_an_event_are_no_event() {
    let mut code = Code::new();
    event_field(&mut code, CHILD, BASE + 0xb00, 8, 1, b"Integer");
    event_field(&mut code, SIBLING, BASE + 0xd00, 8, 2, b"Integer");
    let call = event_call(&mut code, 8);
    assert!(!code.model(&[]).fixed.contains_key(&call));
}

#[test]
fn a_method_called_by_number_from_no_object_is_by_number_only() {
    let mut code = Code::new();
    // mov si, 0xb012; call @CallDynaInst; ret, with EAX no object.
    code.put(MAIN, &[0x66, 0xbe, 0x12, 0xb0]);
    code.call(MAIN + 4, HELPER);
    code.put(MAIN + 9, &[0xc3]);
    code.put(HELPER, &[0x50, 0x51, 0x8b, 0x00]);
    code.call(HELPER + 4, MORE);
    code.put(HELPER + 9, &[0x59, 0x58, 0x74, 2, 0xff, 0xe6, 0xc3]);
    code.put(MORE, &[0xc3]);
    let model = code.model(&[HELPER, MORE]);
    assert_eq!(
        model.by_number_only,
        HashMap::from([(u64::from(MAIN) + 4, 0xb012)])
    );
}

#[test]
fn a_refused_event_in_one_class_is_no_event_for_another() {
    let mut code = Code::new();
    event_field(&mut code, CHILD, BASE + 0xb00, 8, 1, b"Double");
    event_field(&mut code, SIBLING, BASE + 0xd00, 8, 1, b"Integer");
    let call = event_call(&mut code, 8);
    assert!(!code.model(&[]).fixed.contains_key(&call));
}

/// An object of `class` in EAX (`create` from `cell`), moved to EDX, then
/// `mov eax, [edx+12]; call [edx+8]`: the call's address.
fn event_on_new(code: &mut Code, cell: u32) -> u64 {
    constructor(code);
    let at = create(code, MAIN, cell);
    code.put(at, &[0x8b, 0xd0, 0x8b, 0x42, 12, 0xff, 0x52, 8, 0xc3]);
    u64::from(at) + 5
}

#[test]
fn an_event_on_an_object_of_known_class_says_so() {
    let mut code = Code::new();
    event_field(&mut code, CHILD, BASE + 0xb00, 8, 1, b"Integer");
    let call = event_on_new(&mut code, CELLS + 4);
    let model = code.model(&[NEW, HELPER]);
    assert_eq!(
        model.fixed.get(&call),
        Some(&Fixed {
            words: 2,
            known_class: true,
            stdcall: false
        })
    );
}

#[test]
fn an_event_of_a_base_class_is_the_known_classes_when_it_holds_the_field() {
    let mut code = Code::new();
    code.word(PARENT - 40, 16);
    event_field(&mut code, CHILD, BASE + 0xb00, 8, 1, b"Integer");
    let call = event_on_new(&mut code, CELLS);
    let model = code.model(&[NEW, HELPER]);
    assert_eq!(
        model.fixed.get(&call),
        Some(&Fixed {
            words: 2,
            known_class: true,
            stdcall: false
        })
    );
}

#[test]
fn a_base_class_too_small_for_the_field_gives_no_event() {
    let mut code = Code::new();
    event_field(&mut code, CHILD, BASE + 0xb00, 8, 1, b"Integer");
    let call = event_on_new(&mut code, CELLS);
    assert!(!code.model(&[NEW, HELPER]).fixed.contains_key(&call));
}

#[test]
fn classes_that_disagree_about_a_base_classs_field_give_no_event() {
    let mut code = Code::new();
    code.word(PARENT - 40, 16);
    event_field(&mut code, CHILD, BASE + 0xb00, 8, 1, b"Integer");
    event_field(&mut code, SIBLING, BASE + 0xd00, 8, 2, b"Integer");
    let call = event_on_new(&mut code, CELLS);
    assert!(!code.model(&[NEW, HELPER]).fixed.contains_key(&call));
}

#[test]
fn a_string_load_between_the_load_and_the_call_is_no_event() {
    let mut code = Code::new();
    event_field(&mut code, CHILD, BASE + 0xb00, 8, 1, b"Integer");
    let call = event_call(&mut code, 8);
    assert!(code.model(&[]).fixed.contains_key(&call));
    // `lodsd` loads EAX between the load of the event's Self and the call.
    let mut code = Code::new();
    event_field(&mut code, CHILD, BASE + 0xb00, 8, 1, b"Integer");
    code.put(MAIN, &[0x8b, 0x42, 0x0c, 0xad, 0xff, 0x52, 0x08, 0xc3]);
    let call = u64::from(MAIN) + 4;
    assert!(!code.model(&[]).fixed.contains_key(&call));
}

#[test]
fn a_jump_to_the_call_from_elsewhere_is_no_event() {
    let mut code = Code::new();
    event_field(&mut code, CHILD, BASE + 0xb00, 8, 1, b"Integer");
    // `test ecx, ecx; je call; mov eax, [edx+12]; call [edx+8]; ret`: the
    // `je` reaches the call without the load.
    code.put(
        MAIN,
        &[
            0x85, 0xc9, 0x74, 0x03, 0x8b, 0x42, 0x0c, 0xff, 0x52, 0x08, 0xc3,
        ],
    );
    let call = u64::from(MAIN) + 7;
    assert!(!code.model(&[]).fixed.contains_key(&call));
}

#[test]
fn many_properties_of_one_type_keep_one_name() {
    // A class with `COUNT` properties, all of the type info at `TI`.
    const COUNT: u32 = 20;
    const CELL: u32 = BASE + 0xe00;
    const TI: u32 = BASE + 0xe80;
    let info = BASE;
    let mut code = Code::new();
    code.word(CELL, TI);
    code.put(info, &[7, 6]);
    code.put(info + 2, b"TChild");
    code.put(info + 18, &[1, b'U']);
    code.put(info + 20, &(COUNT as u16).to_le_bytes());
    for index in 0..COUNT {
        let at = info + 22 + 28 * index;
        code.word(at, CELL);
        code.word(at + 4, 0xff00_0000 | (0x10 + index));
        code.put(at + 26, &[1, b'E']);
    }
    code.put(TI, &[2, 6]);
    code.put(TI + 2, b"TColor");
    let memory = Memory {
        code: vec![(u64::from(BASE), code.0)],
        data: vec![],
    };
    let mut kinds = Kinds::default();
    let mut charged = 0;
    let mut rows = |count: u32| {
        charged += count;
        Some(count)
    };
    let properties = read_properties(&memory, info, &mut kinds, &mut rows)
        .ok()
        .unwrap();
    assert!(properties.events.is_empty());
    assert_eq!(kinds.by_name.len(), 1);
    assert_eq!(kinds.by_name.get("tcolor"), Some(&2));
    // The table's rows, and one for the name.
    assert_eq!(charged, COUNT + 1);
}

const FACTORY: u32 = BASE + 0xa00;
const CLEAR: u32 = BASE + 0xb00;
const IID: u32 = BASE + 0xc00;
const OTHER_IID: u32 = BASE + 0xd00;
const OTHER: u32 = VARIABLE + 0x10;

/// The index, slot and words of a method of a DirectX 7 interface.
fn dx_method(interface: &str, method: &str) -> (u8, u32, u8) {
    let (index, found) = crate::directx7::INTERFACES
        .iter()
        .enumerate()
        .find(|(_, found)| found.name == interface)
        .expect("interface");
    let found = found
        .methods
        .iter()
        .find(|found| found.name == method)
        .expect("method");
    (index as u8, found.slot, found.words)
}

/// The IID of a DirectX 7 interface, as the bytes in memory.
fn dx_iid(interface: &str) -> Vec<u8> {
    crate::directx7::INTERFACES
        .iter()
        .find(|found| found.name == interface)
        .expect("interface")
        .iid
        .to_vec()
}

/// Machine code written from `at` one piece at a time.
struct Asm {
    at: u32,
    bytes: Vec<u8>,
}

impl Asm {
    fn new(at: u32) -> Self {
        Self {
            at,
            bytes: Vec::new(),
        }
    }

    fn here(&self) -> u32 {
        self.at + self.bytes.len() as u32
    }

    /// `push imm32`.
    fn push(&mut self, value: u32) {
        self.bytes.push(0x68);
        self.bytes.extend(value.to_le_bytes());
    }

    /// `push 0`.
    fn zero(&mut self) {
        self.bytes.extend([0x6a, 0]);
    }

    /// `mov eax, [global]`.
    fn load_eax(&mut self, global: u32) {
        self.bytes.push(0xa1);
        self.bytes.extend(global.to_le_bytes());
    }

    /// `mov eax, imm32`.
    fn mov_eax(&mut self, value: u32) {
        self.bytes.push(0xb8);
        self.bytes.extend(value.to_le_bytes());
    }

    /// `push eax`.
    fn push_eax(&mut self) {
        self.bytes.push(0x50);
    }

    /// A direct call; the call's address.
    fn call(&mut self, target: u32) -> u64 {
        let ip = self.here();
        self.bytes.push(0xe8);
        self.bytes.extend(target.wrapping_sub(ip + 5).to_le_bytes());
        u64::from(ip)
    }

    /// `mov eax, [eax]; call [eax+slot]`; the call's address.
    fn method(&mut self, slot: u32) -> u64 {
        self.bytes.extend([0x8b, 0x00]);
        let ip = self.here();
        self.bytes.extend([0xff, 0x90]);
        self.bytes.extend(slot.to_le_bytes());
        u64::from(ip)
    }

    /// A stdcall method of the object in `global`: `words - 1` zeros, then
    /// the object pushed last, then the call through its table.
    fn on(&mut self, global: u32, slot: u32, words: u8) -> u64 {
        self.load_eax(global);
        for _ in 1..words {
            self.zero();
        }
        self.push_eax();
        self.method(slot)
    }

    /// `ret` at the end, written at `at` into `code`.
    fn finish(mut self, code: &mut Code) {
        self.bytes.push(0xc3);
        code.put(self.at, &self.bytes);
    }
}

/// The factory of DirectX objects: `ret`. `@IntfClear` at `CLEAR`.
fn dx_code() -> Code {
    let mut code = Code::new();
    code.put(FACTORY, &[0xc3]);
    code.put(CLEAR, INTF_CLEAR);
    code.put(IID, &dx_iid("IDirectDraw7"));
    code.put(OTHER_IID, &dx_iid("IDirect3D7"));
    code
}

#[test]
fn a_direct_call_with_an_iid_and_a_global_types_the_global() {
    let mut code = dx_code();
    let mut asm = Asm::new(MAIN);
    // The global first, then the IID: the IID is the first argument.
    asm.push(VARIABLE);
    asm.push(IID);
    asm.call(FACTORY);
    let (_, slot, words) = dx_method("IDirectDraw7", "CreateClipper");
    let call = asm.on(VARIABLE, slot, words);
    asm.finish(&mut code);
    let model = code.model(&[FACTORY, CLEAR]);
    assert_eq!(
        model.fixed.get(&call),
        Some(&Fixed {
            words: 4,
            known_class: true,
            stdcall: true,
        })
    );
    assert!(!model.sites.contains_key(&call));
}

#[test]
fn an_object_given_through_intf_clear_still_types_the_global() {
    let mut code = dx_code();
    let mut asm = Asm::new(MAIN);
    // `@IntfClear` gets the global's address in EAX and hands it back.
    asm.mov_eax(VARIABLE);
    asm.call(CLEAR);
    asm.push_eax();
    asm.push(IID);
    asm.call(FACTORY);
    let (_, slot, words) = dx_method("IDirectDraw7", "CreateClipper");
    let call = asm.on(VARIABLE, slot, words);
    asm.finish(&mut code);
    let model = code.model(&[FACTORY, CLEAR]);
    assert_eq!(model.fixed.get(&call).map(|fixed| fixed.words), Some(4));
}

#[test]
fn a_surface_made_through_a_global_types_the_global_it_is_given_to() {
    let mut code = dx_code();
    let mut asm = Asm::new(MAIN);
    asm.push(VARIABLE);
    asm.push(IID);
    asm.call(FACTORY);
    // CreateSurface(desc, &OTHER, nil) through the table of the global.
    let (_, create_slot, create_words) = dx_method("IDirectDraw7", "CreateSurface");
    asm.load_eax(VARIABLE);
    asm.zero();
    asm.push(OTHER);
    asm.zero();
    asm.push_eax();
    let create = asm.method(create_slot);
    let (_, blt_slot, blt_words) = dx_method("IDirectDrawSurface7", "Blt");
    let blt = asm.on(OTHER, blt_slot, blt_words);
    asm.finish(&mut code);
    let model = code.model(&[FACTORY, CLEAR]);
    assert_eq!(
        model.fixed.get(&create).map(|fixed| fixed.words),
        Some(create_words)
    );
    assert_eq!(model.fixed.get(&blt).map(|fixed| fixed.words), Some(6));
}

#[test]
fn a_global_given_two_interfaces_is_of_no_known_one() {
    let mut code = dx_code();
    let mut asm = Asm::new(MAIN);
    asm.push(VARIABLE);
    asm.push(IID);
    asm.call(FACTORY);
    asm.push(VARIABLE);
    asm.push(OTHER_IID);
    asm.call(FACTORY);
    let (_, slot, words) = dx_method("IDirectDraw7", "CreateClipper");
    let call = asm.on(VARIABLE, slot, words);
    asm.finish(&mut code);
    let model = code.model(&[FACTORY, CLEAR]);
    assert!(!model.fixed.contains_key(&call));
}

#[test]
fn a_method_whose_object_is_not_the_last_argument_is_no_call_through_it() {
    let mut code = dx_code();
    let mut asm = Asm::new(MAIN);
    asm.push(VARIABLE);
    asm.push(IID);
    asm.call(FACTORY);
    // The object is pushed first, so it is the last argument.
    asm.load_eax(VARIABLE);
    asm.push_eax();
    asm.zero();
    asm.zero();
    asm.zero();
    let call = asm.method(0x10);
    asm.finish(&mut code);
    let model = code.model(&[FACTORY, CLEAR]);
    assert!(!model.fixed.contains_key(&call));
}

#[test]
fn the_address_first_then_the_iid_of_a_direct_call_types_the_global() {
    let mut code = dx_code();
    let mut asm = Asm::new(MAIN);
    // The IID pushed first is the second argument, the global the first.
    asm.push(IID);
    asm.push(VARIABLE);
    asm.call(FACTORY);
    let (_, slot, words) = dx_method("IDirectDraw7", "CreateClipper");
    let call = asm.on(VARIABLE, slot, words);
    asm.finish(&mut code);
    let model = code.model(&[FACTORY, CLEAR]);
    assert_eq!(model.fixed.get(&call).map(|fixed| fixed.words), Some(4));
}

#[test]
fn a_query_interface_through_a_table_types_the_out_global_by_its_iid() {
    let mut code = dx_code();
    let mut asm = Asm::new(MAIN);
    asm.push(VARIABLE);
    asm.push(IID);
    asm.call(FACTORY);
    // QueryInterface(self, IID of IDirect3D7, &OTHER): the IID first, then
    // the address.
    asm.push(OTHER);
    asm.push(OTHER_IID);
    asm.load_eax(VARIABLE);
    asm.push_eax();
    asm.method(0x0);
    let (_, slot, words) = dx_method("IDirect3D7", "CreateDevice");
    let call = asm.on(OTHER, slot, words);
    asm.finish(&mut code);
    let model = code.model(&[FACTORY, CLEAR]);
    assert_eq!(model.fixed.get(&call).map(|fixed| fixed.words), Some(words));
}

#[test]
fn a_full_push_buffer_keeps_the_arguments_of_the_next_call() {
    let mut code = dx_code();
    let mut asm = Asm::new(MAIN);
    asm.push(VARIABLE);
    asm.push(IID);
    asm.call(FACTORY);
    // Sixteen pushes fill the buffer; the first argument of the call is
    // the seventeenth push.
    for _ in 0..16 {
        asm.zero();
    }
    let (_, slot, words) = dx_method("IDirectDraw7", "CreateClipper");
    let call = asm.on(VARIABLE, slot, words);
    asm.finish(&mut code);
    let model = code.model(&[FACTORY, CLEAR]);
    assert_eq!(model.fixed.get(&call).map(|fixed| fixed.words), Some(4));
}

/// An object type at `OBJECT`, where its methods run.
const OBJECT: u32 = BASE + 0xa00;

impl Code {
    /// An object type at `cell`: the size of its objects, the table pointer
    /// and the methods.
    fn object(&mut self, cell: u32, size: u32, pointer: u32, methods: &[u32]) {
        self.word(cell, cell + 12);
        self.word(cell + 4, size);
        self.word(cell + 8, pointer);
        for (index, &method) in methods.iter().enumerate() {
            self.word(cell + 12 + 4 * index as u32, method);
        }
    }
}

/// The routine at `ROUTINE`, which only `MAIN` stores as a method pointer
/// into an object field: `mov eax, VARIABLE; mov ecx, [eax+4]; call [ecx+4]`,
/// the object of the table pointer at offset 4.
const ROUTINE: u32 = BASE + 0x700;

/// The object-field store `mov dword [eax+0x43], at; ret` in `MAIN`.
fn store_of(at: u32) -> Vec<u8> {
    let mut store = vec![0xc7, 0x40, 0x43];
    store.extend(at.to_le_bytes());
    store.push(0xc3);
    store
}

/// `mov eax, VARIABLE; mov ecx, [eax+4]; call [ecx+4]; ret`.
fn stored_routine() -> Vec<u8> {
    let mut body = vec![0xb8];
    body.extend(VARIABLE.to_le_bytes());
    body.extend([0x8b, 0x48, 0x04, 0xff, 0x51, 0x04, 0xc3]);
    body
}

#[test]
fn a_call_in_a_routine_only_stored_as_a_pointer_is_read() {
    let mut code = Code::new();
    code.object(OBJECT, 8, 4, &[DRAW, CLICK]);
    code.put(MAIN, &store_of(ROUTINE));
    code.put(ROUTINE, &stored_routine());
    let model = code.model(&[]);
    assert_eq!(model.by_table.get(&(u64::from(ROUTINE) + 8)), Some(&(4, 4)));
}

#[test]
fn a_stored_constant_not_aligned_to_four_is_no_entry() {
    let mut code = Code::new();
    code.object(OBJECT, 8, 4, &[DRAW, CLICK]);
    code.put(MAIN, &store_of(ROUTINE + 2));
    code.put(ROUTINE + 2, &stored_routine());
    let model = code.model(&[]);
    assert!(model.by_table.is_empty());
}

#[test]
fn an_object_type_is_read() {
    let mut code = Code::new();
    code.object(OBJECT, 8, 4, &[DRAW, CLICK]);
    let model = code.model(&[]);
    assert_eq!(model.classes.object_methods(4, 0), BTreeSet::from([DRAW]),);
    assert_eq!(model.classes.object_methods(4, 4), BTreeSet::from([CLICK]),);
}

#[test]
fn an_object_type_followed_by_a_type_cell_and_text_keeps_its_methods() {
    let mut code = Code::new();
    code.object(OBJECT, 8, 4, &[DRAW, CLICK]);
    code.word(OBJECT + 20, OBJECT + 24);
    code.put(OBJECT + 24, b"\x04text");
    let model = code.model(&[]);
    assert_eq!(model.classes.object_methods(4, 0), BTreeSet::from([DRAW]));
    assert_eq!(model.classes.object_methods(4, 4), BTreeSet::from([CLICK]));
}

#[test]
fn a_slot_some_object_type_lacks_has_no_method() {
    let mut code = Code::new();
    code.object(OBJECT, 8, 4, &[DRAW, CLICK]);
    code.object(OBJECT + 0x40, 8, 4, &[DRAW]);
    let model = code.model(&[]);
    assert_eq!(model.classes.object_methods(4, 0), BTreeSet::from([DRAW]));
    assert!(model.classes.object_methods(4, 4).is_empty());
}

#[test]
fn a_cell_with_a_wrong_size_pointer_or_method_is_no_object_type() {
    let cases: [(u32, u32, &[u32]); 6] = [
        (2, 4, &[DRAW]),
        (MAX_OBJECT_SIZE + 4, 4, &[DRAW]),
        (8, 5, &[DRAW]),
        (8, u32::MAX, &[DRAW]),
        (8, 4, &[0x1234]),
        (8, 4, &[]),
    ];
    for (size, pointer, methods) in cases {
        let mut code = Code::new();
        code.object(OBJECT, size, pointer, methods);
        let model = code.model(&[]);
        assert!(model.classes.objects.is_empty(), "{size} {pointer:x}");
    }
}

#[test]
fn a_call_through_an_object_type_is_recorded() {
    let mut code = Code::new();
    code.object(OBJECT, 8, 4, &[DRAW, CLICK]);
    // mov edx, [eax+4]; call [edx+4]; ret
    code.put(MAIN, &[0x8b, 0x50, 4, 0xff, 0x52, 4, 0xc3]);
    let model = code.model(&[]);
    assert_eq!(
        model.by_table,
        HashMap::from([(u64::from(MAIN) + 3, (4, 4))])
    );
}

#[test]
fn eax_rewritten_after_the_load_is_not_a_table_call() {
    let mut code = Code::new();
    code.object(OBJECT, 8, 4, &[DRAW, CLICK]);
    // mov edx, [eax+4]; mov eax, ebx; call [edx+4]; ret
    code.put(MAIN, &[0x8b, 0x50, 4, 0x8b, 0xc3, 0xff, 0x52, 4, 0xc3]);
    let model = code.model(&[]);
    assert!(model.by_table.is_empty());
}

#[test]
fn an_object_of_a_known_class_is_no_table_call() {
    let mut code = Code::new();
    code.object(OBJECT, 8, 4, &[DRAW, CLICK]);
    constructor(&mut code);
    let at = create(&mut code, MAIN, CELLS);
    // mov edx, [eax+4]; call [edx+4]; ret
    code.put(at, &[0x8b, 0x50, 4, 0xff, 0x52, 4, 0xc3]);
    let model = code.model(&[NEW, HELPER]);
    assert!(model.by_table.is_empty());
}
