//! Arguments the callee provably does not read, in a sweep and in one function
//! decompiled alone.

use super::every_kind::plan_of_026;
use super::outputs_025_keys::swept;
use super::*;

/// `g` returns its argument. `h` changes no argument register. `f` is
/// `h(5, 6); return g(1);`, so RSI still holds the 6 at the second call.
/// `caller` calls `f`, whose signature it takes from the code of `f`.
fn image() -> (Vec<u8>, [u64; 4]) {
    const START: u64 = 0x40_1000;
    let starts = [START, START + 0x10, START + 0x20, START + 0x50];
    let [g, h, f, caller] = starts;
    let mut code = vec![0x90; 0x70];
    let mut put = |at: u64, bytes: &[u8]| {
        let at = (at - START) as usize;
        code[at..at + bytes.len()].copy_from_slice(bytes);
    };
    let call = |at: u64, to: u64| {
        let mut bytes = [0xe8, 0, 0, 0, 0];
        bytes[1..].copy_from_slice(&(to.wrapping_sub(at + 5) as u32).to_le_bytes());
        bytes
    };
    put(g, &[0x89, 0xf8, 0xc3]); // mov eax, edi; ret
    put(h, &[0xb8, 1, 0, 0, 0, 0xc3]); // mov eax, 1; ret
    put(f, &[0x48, 0x83, 0xec, 8]); // sub rsp, 8
    put(f + 4, &[0xbf, 5, 0, 0, 0, 0xbe, 6, 0, 0, 0]); // mov edi, 5; mov esi, 6
    put(f + 14, &call(f + 14, h));
    put(f + 19, &[0xbf, 1, 0, 0, 0]); // mov edi, 1
    put(f + 24, &call(f + 24, g));
    put(f + 29, &[0x48, 0x83, 0xc4, 8, 0xc3]); // add rsp, 8; ret
    put(caller, &[0x48, 0x83, 0xec, 8]);
    put(caller + 4, &call(caller + 4, f));
    put(caller + 9, &[0x48, 0x83, 0xc4, 8, 0xc3]);
    let sizes = [3, 6, 34, 14];
    let functions: Vec<_> = starts.into_iter().zip(sizes).collect();
    (
        crate::jump_table::elf_of_functions(&code, &functions, &[]),
        starts,
    )
}

/// The register an earlier call left over is no argument in the sweep, in the
/// same function alone, or where a caller reads the function; a plan of 0.2.6
/// still has it, whichever of the two plans comes first.
#[test]
fn a_sweep_and_one_function_alone_drop_the_same_argument() -> Result<()> {
    use crate::onecall::{DecompileOptions, Session, Subject, answered, decompile};
    let (bytes, [_, _, f, caller]) = image();
    let calls = |text: &str| -> Vec<usize> {
        text.lines()
            .filter(|line| line.contains("return "))
            .map(|line| line.split(", ").count())
            .collect()
    };
    let fixture = Fixture::build_with_bytes(&bytes);
    let plan = fixture.prepare();
    let (_, now) = swept(&fixture, &plan.sweep_id, f)?;
    assert_eq!(calls(&now), [1], "{now}");
    let (_, called) = swept(&fixture, &plan.sweep_id, caller)?;

    // Alone, from a store that holds nothing of the sweep, the caller first.
    let other = Fixture::build_with_bytes(&bytes);
    let (root, id) = (&other.root, &other.binary_id);
    let open = || -> Result<(PathBuf, crate::lookup::OpenedImage)> {
        let snapshot = open_snapshot(root, id)?;
        let image =
            crate::lookup::open_image(&snapshot, |path| ImageSource::resolve_in_store(root, path))?;
        Ok((snapshot, image))
    };
    for (address, expected) in [(caller, &called), (f, &now)] {
        let session = Session::new(root, id, &open);
        let reply = answered(&session, |session| {
            decompile(
                session,
                &Subject::Address(address),
                DecompileOptions::default(),
            )
        });
        let single = reply["pseudocode"].as_str().map(str::trim_end);
        assert_eq!(single, Some(expected.trim_end()));
    }

    let earlier = plan_of_026(&fixture.root, &fixture.binary_id)?;
    assert_ne!(earlier, plan.sweep_id);
    let (_, before) = swept(&fixture, &earlier, f)?;
    assert_eq!(calls(&before), [2], "{before}");

    // The older plan first: the new one takes no answer from it.
    let third = Fixture::build_with_bytes(&bytes);
    let earlier = plan_of_026(&third.root, &third.binary_id)?;
    assert_eq!(swept(&third, &earlier, f)?.1, before);
    let plan = third.prepare();
    assert_eq!(swept(&third, &plan.sweep_id, f)?.1, now);
    assert_eq!(swept(&third, &plan.sweep_id, caller)?.1, called);
    Ok(())
}

/// A part of a function: code, or a call of or a jump to another function.
enum Part {
    Code(&'static [u8]),
    Call(usize),
    Jump(usize),
    /// As many `nop`.
    Nops(usize),
}

/// An image with `functions` one behind the other, and where they start.
fn image_of(functions: &[Vec<Part>]) -> (Vec<u8>, Vec<u64>) {
    const START: u64 = 0x40_1000;
    let length = |part: &Part| match part {
        Part::Code(bytes) => bytes.len(),
        Part::Call(_) | Part::Jump(_) => 5,
        Part::Nops(count) => *count,
    };
    let sizes: Vec<usize> = functions
        .iter()
        .map(|parts| parts.iter().map(length).sum())
        .collect();
    let mut starts = vec![START];
    for size in &sizes {
        starts.push((starts.last().unwrap() + *size as u64 + 1).next_multiple_of(16));
    }
    let mut code = vec![0xcc; (starts.pop().unwrap() - START) as usize];
    for (parts, start) in functions.iter().zip(&starts) {
        let mut at = *start;
        for part in parts {
            let branch = |opcode: u8, to: usize| {
                let mut bytes = vec![opcode];
                bytes.extend((starts[to].wrapping_sub(at + 5) as u32).to_le_bytes());
                bytes
            };
            let bytes = match part {
                Part::Code(bytes) => bytes.to_vec(),
                Part::Call(to) => branch(0xe8, *to),
                Part::Jump(to) => branch(0xe9, *to),
                Part::Nops(count) => vec![0x90; *count],
            };
            let from = (at - START) as usize;
            code[from..from + bytes.len()].copy_from_slice(&bytes);
            at += bytes.len() as u64;
        }
    }
    let functions: Vec<_> = starts
        .iter()
        .copied()
        .zip(sizes.iter().map(|&size| size as u64))
        .collect();
    (
        crate::jump_table::elf_of_functions(&code, &functions, &[]),
        starts,
    )
}

/// `h(5, 6); return g(1);` for one `g` after the other: RSI is dropped only
/// where all the code that `g` hands it on to was read and does not use it.
#[test]
fn a_callee_keeps_the_argument_unless_all_its_code_leaves_the_register_unread() -> Result<()> {
    use Part::{Call, Code, Jump, Nops};
    const ENTER: Part = Code(&[0x48, 0x83, 0xec, 8]); // sub rsp, 8
    const LEAVE: Part = Code(&[0x48, 0x83, 0xc4, 8, 0xc3]); // add rsp, 8; ret
    const FIRST: Part = Code(&[0x89, 0xf8, 0xc3]); // mov eax, edi; ret
    const SECOND: Part = Code(&[0x89, 0xf0, 0xc3]); // mov eax, esi; ret
    let cases: Vec<(&str, usize, Vec<Vec<Part>>)> = vec![
        ("reads RDI only", 1, vec![vec![FIRST]]),
        (
            "reads RSI on one path",
            2,
            // test edi, edi; je ret; mov eax, esi; ret
            vec![vec![Code(&[0x85, 0xff, 0x74, 2, 0x89, 0xf0, 0xc3])]],
        ),
        (
            "writes ESI before it reads it",
            1,
            // xor esi, esi; mov eax, edi; add eax, esi; ret
            vec![vec![Code(&[0x31, 0xf6, 0x89, 0xf8, 0x01, 0xf0, 0xc3])]],
        ),
        (
            "writes only the low byte of RSI",
            2,
            // mov sil, dil; mov eax, esi; ret
            vec![vec![Code(&[0x40, 0x88, 0xfe]), SECOND]],
        ),
        (
            "jumps to a reader of RDI",
            1,
            vec![vec![Nops(1), Jump(4)], vec![FIRST]],
        ),
        (
            "jumps to a reader of RSI",
            2,
            vec![vec![Nops(1), Jump(4)], vec![SECOND]],
        ),
        (
            "reads RSI behind a call that leaves it alone",
            2,
            vec![vec![ENTER, Call(1), Code(&[0x89, 0xf0]), LEAVE]],
        ),
        (
            "goes on through a pointer",
            2,
            vec![vec![Code(&[0xff, 0xe7])]], // jmp rdi
        ),
        (
            "goes on through a slot of the file",
            2,
            vec![vec![Code(&[0xff, 0x25, 0, 0, 0x10, 0])]], // jmp [rip + 0x100000]
        ),
        (
            "calls through a pointer",
            2,
            vec![vec![ENTER, Code(&[0xff, 0xd7]), LEAVE]], // call rdi
        ),
        (
            "goes on through a table that is not in the file",
            2,
            // cmp edi, 3; ja ret; jmp [rdi * 8 + 0x500000]; ret
            vec![vec![Code(&[
                0x83, 0xff, 3, 0x77, 7, 0xff, 0x24, 0xfd, 0, 0, 0x50, 0, 0xc3,
            ])]],
        ),
        (
            "calls one that calls it back, and neither reads RSI",
            1,
            vec![
                vec![ENTER, Code(&[0xff, 0xcf, 0x78, 5]), Call(4), LEAVE],
                vec![ENTER, Call(3), LEAVE],
            ],
        ),
        (
            "calls one that calls it back and reads RSI",
            2,
            vec![
                vec![ENTER, Code(&[0xff, 0xcf, 0x78, 5]), Call(4), LEAVE],
                vec![ENTER, Code(&[0x01, 0xf7]), Call(3), LEAVE],
            ],
        ),
        (
            "saves its registers for variable arguments",
            2,
            // test al, al; je +5; movaps [rsp - 0x58], xmm0;
            // mov [rsp - 0x80], rsi; mov eax, edi; ret
            vec![vec![
                Code(&[0x84, 0xc0, 0x74, 5, 0x0f, 0x29, 0x44, 0x24, 0xa8]),
                Code(&[0x48, 0x89, 0x74, 0x24, 0x80]),
                FIRST,
            ]],
        ),
        (
            "calls itself and reads RDI only",
            1,
            // dec edi; js ret
            vec![vec![ENTER, Code(&[0xff, 0xcf, 0x78, 5]), Call(3), LEAVE]],
        ),
        (
            "calls itself and reads RSI",
            2,
            vec![vec![
                ENTER,
                Code(&[0xff, 0xcf, 0x78, 7, 0x01, 0xf7]), // add edi, esi
                Call(3),
                LEAVE,
            ]],
        ),
        (
            "is the first of four functions",
            1,
            vec![
                vec![Nops(1), Jump(4)],
                vec![Nops(1), Jump(5)],
                vec![Nops(1), Jump(6)],
                vec![FIRST],
            ],
        ),
        (
            "is the first of five functions",
            2,
            vec![
                vec![Nops(1), Jump(4)],
                vec![Nops(1), Jump(5)],
                vec![Nops(1), Jump(6)],
                vec![Nops(1), Jump(7)],
                vec![FIRST],
            ],
        ),
        (
            "has bytes on one path that are no instruction",
            2,
            // test edi, edi; je +3; mov eax, edi; ret; (invalid)
            vec![vec![Code(&[0x85, 0xff, 0x74, 3, 0x89, 0xf8, 0xc3, 0x06])]],
        ),
        ("has 512 instructions", 1, vec![vec![Nops(510), FIRST]]),
        ("has 513 instructions", 2, vec![vec![Nops(511), FIRST]]),
    ];
    let mut wrong = Vec::new();
    for (name, expected, callee) in cases {
        let mut functions = vec![
            // mov edi, 5; mov esi, 6; h(..); mov edi, 1; g(..)
            vec![
                ENTER,
                Code(&[0xbf, 5, 0, 0, 0, 0xbe, 6, 0, 0, 0]),
                Call(1),
                Code(&[0xbf, 1, 0, 0, 0]),
                Call(3),
                LEAVE,
            ],
            vec![Code(&[0xb8, 1, 0, 0, 0, 0xc3])], // mov eax, 1; ret
            vec![Code(&[0xc3])],
        ];
        functions.extend(callee);
        let (bytes, starts) = image_of(&functions);
        let fixture = Fixture::build_with_bytes(&bytes);
        let plan = fixture.prepare();
        let (_, text) = swept(&fixture, &plan.sweep_id, starts[0])?;
        // The image gives all functions one name. The last call is that of `g`.
        let list = text
            .rsplit_once("switch_fn(")
            .and_then(|(_, rest)| rest.split_once(')'));
        let count = list.map(|(list, _)| list.split(", ").count());
        if count != Some(expected) {
            wrong.push(format!("{name}: {count:?}, not {expected}\n{text}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

/// `f(p)` stores what it loaded and calls `g(p)`. Neither the RDX it loaded
/// into nor the RSI it received is an argument, so `f` has one parameter, also
/// for its own caller, alone and in the sweep.
#[test]
fn a_function_loses_the_parameter_it_only_seemed_to_hand_on() -> Result<()> {
    use Part::{Call, Code};
    let functions = |callee: &'static [u8]| {
        [
            // sub rsp, 8; mov edx, [rdi]; mov [rdi + 4], edx; g(..)
            vec![
                Code(&[0x48, 0x83, 0xec, 8, 0x8b, 0x17, 0x89, 0x57, 4]),
                Call(1),
                Code(&[0x48, 0x83, 0xc4, 8, 0xc3]),
            ],
            vec![Code(callee)],
        ]
    };
    // mov eax, [rdi]; ret, and mov eax, [rdi]; add eax, edx; ret
    for (callee, parameters) in [
        (&[0x8b, 0x07, 0xc3][..], 1),
        (&[0x8b, 0x07, 0x01, 0xd0, 0xc3][..], 2),
    ] {
        let (bytes, starts) = image_of(&functions(callee));
        let fixture = Fixture::build_with_bytes(&bytes);
        let plan = fixture.prepare();
        let (_, text) = swept(&fixture, &plan.sweep_id, starts[0])?;
        let (_, rest) = text.split_once("switch_fn(").unwrap();
        let list = rest.split_once(") {").unwrap().0;
        assert_eq!(list.split(", ").count(), parameters, "{text}");
    }
    Ok(())
}

/// `from(p)` loads its arguments from `p`, uses them and calls a function that
/// hands them on in the same registers to one with variable arguments, which
/// saves all of them. Which of the saved ones are used depends on the format, so
/// the last one stays in the call whatever the format is, and no function on the
/// way loses a parameter or an argument that a plan without the rule gives it.
#[test]
fn an_argument_handed_on_to_variable_arguments_stays() -> Result<()> {
    use Part::{Call, Code, Jump};
    // mov REG, [rdi + 8 * n] and add rax, REG for RSI, RDX, RCX, R8 and R9
    const LOADS: [&[u8]; 5] = [
        &[0x48, 0x8b, 0x77, 0x08],
        &[0x48, 0x8b, 0x57, 0x10],
        &[0x48, 0x8b, 0x4f, 0x18],
        &[0x4c, 0x8b, 0x47, 0x20],
        &[0x4c, 0x8b, 0x4f, 0x28],
    ];
    const USES: [&[u8]; 5] = [
        &[0x48, 0x01, 0xf0],
        &[0x48, 0x01, 0xd0],
        &[0x48, 0x01, 0xc8],
        &[0x4c, 0x01, 0xc0],
        &[0x4c, 0x01, 0xc8],
    ];
    const FORMATS: [(&str, &[u8]); 3] = [
        // mov edi, 0x403000
        ("constant", &[0xbf, 0, 0x30, 0x40, 0]),
        // mov rdi, [rip + 0x100000]
        ("from memory", &[0x48, 0x8b, 0x3d, 0, 0, 0x10, 0]),
        (
            "chosen",
            // mov eax, [rip + 0x100000]; mov edi, 0x403010; test eax, eax;
            // mov eax, 0x403000; cmovne rdi, rax
            &[
                0x8b, 0x05, 0, 0, 0x10, 0, 0xbf, 0x10, 0x30, 0x40, 0, 0x85, 0xc0, 0xb8, 0, 0x30,
                0x40, 0, 0x48, 0x0f, 0x45, 0xf8,
            ],
        ),
    ];
    let variable = || {
        vec![
            // sub rsp, 0xd8; test al, al; je +5; movaps [rsp + 0x50], xmm0
            Code(&[0x48, 0x81, 0xec, 0xd8, 0, 0, 0, 0x84, 0xc0, 0x74, 5]),
            Code(&[0x0f, 0x29, 0x44, 0x24, 0x50]),
            // mov [rsp + 0x28], rsi; .. rdx; .. rcx; .. r8; .. r9
            Code(&[0x48, 0x89, 0x74, 0x24, 0x28, 0x48, 0x89, 0x54, 0x24, 0x30]),
            Code(&[0x48, 0x89, 0x4c, 0x24, 0x38, 0x4c, 0x89, 0x44, 0x24, 0x40]),
            Code(&[0x4c, 0x89, 0x4c, 0x24, 0x48]),
            // lea rsi, [rsp + 0x20]; read(..); add rsp, 0xd8; ret
            Code(&[0x48, 0x8d, 0x74, 0x24, 0x20]),
            Call(0),
            Code(&[0x48, 0x81, 0xc4, 0xd8, 0, 0, 0, 0xc3]),
        ]
    };
    let mut wrong = Vec::new();
    for last in 1..5 {
        for (format, set) in FORMATS {
            for reads_itself in [false, true] {
                let from = |to| {
                    // xor eax, eax; mov r10, [rdi]
                    let mut parts = vec![Code(&[0x31, 0xc0, 0x4c, 0x8b, 0x17])];
                    parts.extend(LOADS[..=last].iter().map(|bytes| Code(bytes)));
                    parts.extend(USES[..=last].iter().map(|bytes| Code(bytes)));
                    // mov [rip + 0x100000], rax; mov rdi, r10; jmp g
                    parts.push(Code(&[0x48, 0x89, 0x05, 0, 0, 0x10, 0]));
                    parts.extend([Code(&[0x4c, 0x89, 0xd7]), Jump(to)]);
                    parts
                };
                let mut handing = Vec::new();
                if reads_itself {
                    // xor eax, eax; add rax, REG; ..; mov [rdi], rax
                    handing.push(Code(&[0x31, 0xc0]));
                    handing.extend(USES[..=last].iter().map(|bytes| Code(bytes)));
                    handing.push(Code(&[0x48, 0x89, 0x07]));
                }
                // xor eax, eax: no vector register is used
                handing.extend([Code(set), Code(&[0x31, 0xc0]), Jump(1)]);
                let functions = vec![
                    // mov rax, [rsi]; add rax, [rdi]; ret
                    vec![Code(&[0x48, 0x8b, 0x06, 0x48, 0x03, 0x07, 0xc3])],
                    variable(),
                    handing,
                    // mov dword ptr [rip + 0x100000], 1
                    vec![Code(&[0xc7, 0x05, 0, 0, 0x10, 0, 1, 0, 0, 0]), Jump(2)],
                    // sub rsp, 8; g(..); add rsp, 8; ret
                    vec![
                        Code(&[0x48, 0x83, 0xec, 8]),
                        Call(2),
                        Code(&[0x48, 0x83, 0xc4, 8, 0xc3]),
                    ],
                    from(1),
                    from(2),
                    from(3),
                    from(4),
                ];
                let (bytes, starts) = image_of(&functions);
                let fixture = Fixture::build_with_bytes(&bytes);
                let plan = fixture.prepare();
                let earlier = plan_of_026(&fixture.root, &fixture.binary_id)?;
                for (index, &start) in starts.iter().enumerate().skip(1) {
                    let (_, now) = swept(&fixture, &plan.sweep_id, start)?;
                    let (_, before) = swept(&fixture, &earlier, start)?;
                    let count = |text: &str| {
                        let (_, rest) = text.rsplit_once("switch_fn(").unwrap();
                        rest.split_once(')').unwrap().0.split(", ").count()
                    };
                    if now != before || index > 4 && count(&now) != last + 2 {
                        wrong.push(format!(
                            "{last} {format} {reads_itself} {index}\n{before}\n{now}"
                        ));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

/// `f(p)` needs RDI for itself and calls a function that writes RDI before it
/// reads it. Where code on the way is not known, a register behind RDI may be
/// read all the same. The list is empty then, and does not say that the
/// arguments are unknown. A register behind RDI that is read keeps RDI in it.
#[test]
fn a_call_left_without_arguments_does_not_say_that_they_are_unknown() -> Result<()> {
    use Part::{Call, Code, Jump};
    // sub rsp, 8; mov edi, 1
    const OWN: &[u8] = &[0x48, 0x83, 0xec, 8, 0xbf, 1, 0, 0, 0];
    // add rsp, 8; ret
    const END: &[u8] = &[0x48, 0x83, 0xc4, 8, 0xc3];
    const LISTED: &str = "(v1) /* arguments inferred */";
    let callees = [
        // mov edi, 1; mov eax, edi; ret
        (
            "reads none",
            vec![Code(&[0xbf, 1, 0, 0, 0, 0x89, 0xf8, 0xc3])],
            "()",
        ),
        (
            "calls one that calls through a pointer",
            vec![Code(OWN), Call(5), Code(END)],
            "()",
        ),
        // test eax, eax; je over the call; the call's callee reads RCX
        (
            "hands RCX on along one path",
            vec![
                Code(OWN),
                Code(&[0x8b, 0x05, 0, 0, 0x10, 0, 0x85, 0xc0, 0x74, 5]),
                Call(2),
                Code(END),
            ],
            LISTED,
        ),
        ("hands RCX on", vec![Code(OWN), Call(2), Code(END)], LISTED),
        // mov edi, 1; xor eax, eax
        (
            "hands on to variable arguments",
            vec![Code(&[0xbf, 1, 0, 0, 0, 0x31, 0xc0]), Jump(3)],
            LISTED,
        ),
    ];
    for (name, callee, expected) in callees {
        let functions = [
            // sub rsp, 8; mov rdi, [rdi]; mov eax, [rdi];
            // mov [rip + 0x100000], eax
            vec![
                Code(&[0x48, 0x83, 0xec, 8, 0x48, 0x8b, 0x3f, 0x8b, 0x07]),
                Code(&[0x89, 0x05, 0, 0, 0x10, 0]),
                Call(1),
                Code(END),
            ],
            callee,
            // mov rax, rcx; add rax, rdi; ret
            vec![Code(&[0x48, 0x89, 0xc8, 0x48, 0x01, 0xf8, 0xc3])],
            // sub rsp, 0x38; mov [rsp + 8], rsi; .. rdx; .. rcx; .. r8; .. r9
            vec![
                Code(&[0x48, 0x83, 0xec, 0x38, 0x48, 0x89, 0x74, 0x24, 8]),
                Code(&[0x48, 0x89, 0x54, 0x24, 0x10, 0x48, 0x89, 0x4c, 0x24, 0x18]),
                Code(&[0x4c, 0x89, 0x44, 0x24, 0x20, 0x4c, 0x89, 0x4c, 0x24, 0x28]),
                // lea rsi, [rsp]; g(..); add rsp, 0x38; ret
                Code(&[0x48, 0x8d, 0x34, 0x24]),
                Call(4),
                Code(&[0x48, 0x83, 0xc4, 0x38, 0xc3]),
            ],
            // mov rax, [rsi]; add rax, rdi; ret
            vec![Code(&[0x48, 0x8b, 0x06, 0x48, 0x01, 0xf8, 0xc3])],
            // sub rsp, 8; mov rax, [rip + 0x100000]; call rax
            vec![
                Code(&[0x48, 0x83, 0xec, 8, 0x48, 0x8b, 0x05, 0, 0, 0x10, 0]),
                Code(&[0xff, 0xd0]),
                Code(END),
            ],
        ];
        let (bytes, starts) = image_of(&functions);
        let fixture = Fixture::build_with_bytes(&bytes);
        let list = |text: &str| {
            let (_, rest) = text.rsplit_once("switch_fn").unwrap();
            rest.split_once(';').unwrap().0.to_owned()
        };
        let plan = fixture.prepare();
        let (_, now) = swept(&fixture, &plan.sweep_id, starts[0])?;
        assert_eq!(list(&now), expected, "{name}: {now}");
        let earlier = plan_of_026(&fixture.root, &fixture.binary_id)?;
        let (_, before) = swept(&fixture, &earlier, starts[0])?;
        // Code that is all there and reads nothing showed it before.
        let expected = if name == "reads none" { "()" } else { LISTED };
        assert_eq!(list(&before), expected, "{name}: {before}");
    }
    Ok(())
}

/// `f` jumps to `g`. Where `f` set RDI for itself and `g` cannot read it, the jump
/// lists nothing, and `g` may still read what `f` received, on the stack too.
/// Where `f` set no register, or moved the one it saved back, no argument is
/// dropped, and the text stays.
#[test]
fn a_jump_left_without_arguments_is_forwarded() -> Result<()> {
    use Part::{Call, Code, Jump, Nops};
    const FORWARDED: &str = "(/* forwarded */)";
    const UNKNOWN: &str = "(/* unknown arguments */)";
    const LISTED: &str = "(v1) /* arguments inferred */";
    let used = || {
        // mov rdi, [rdi]; mov eax, [rdi]; mov [rip + 0x100000], eax
        vec![
            Code(&[0x48, 0x8b, 0x3f, 0x8b, 0x07, 0x89, 0x05, 0, 0, 0x10, 0]),
            Jump(1),
        ]
    };
    let untouched = || vec![Nops(1), Jump(1)];
    let restored = || {
        // push rbx; mov rbx, rdi; h(..); mov rdi, rbx; pop rbx
        vec![
            Code(&[0x53, 0x48, 0x89, 0xfb]),
            Call(3),
            Code(&[0x48, 0x89, 0xdf, 0x5b]),
            Jump(1),
        ]
    };
    // mov edi, 1; mov eax, edi; ret
    let none = || vec![Code(&[0xbf, 1, 0, 0, 0, 0x89, 0xf8, 0xc3])];
    // mov rax, [rsp + 8]; ret
    let stack = || vec![Code(&[0x48, 0x8b, 0x44, 0x24, 8, 0xc3])];
    // lea rax, [rsp + 8]; ret
    let address = || vec![Code(&[0x48, 0x8d, 0x44, 0x24, 8, 0xc3])];
    // sub rsp, 8; mov edi, 1, and then a call of one that calls through a pointer:
    // it may read every other register.
    let pointer = |first: &'static [u8]| {
        vec![
            Code(&[0x48, 0x83, 0xec, 8, 0xbf, 1, 0, 0, 0]),
            Code(first),
            Call(2),
            Code(&[0x48, 0x83, 0xc4, 8, 0xc3]),
        ]
    };
    // mov rax, [rsp + 0x10]; mov [rip + 0x100000], rax
    const LOAD: &[u8] = &[
        0x48, 0x8b, 0x44, 0x24, 0x10, 0x48, 0x89, 0x05, 0, 0, 0x10, 0,
    ];
    // lea rax, [rsp + 0x10]; mov [rip + 0x100000], rax
    const ADDRESS: &[u8] = &[
        0x48, 0x8d, 0x44, 0x24, 0x10, 0x48, 0x89, 0x05, 0, 0, 0x10, 0,
    ];
    for (name, caller, callee, now, before) in [
        ("used, none", used(), none(), FORWARDED, FORWARDED),
        ("used, stack", used(), stack(), FORWARDED, FORWARDED),
        ("used, address", used(), address(), FORWARDED, FORWARDED),
        ("used, pointer", used(), pointer(&[]), FORWARDED, LISTED),
        (
            "used, pointer, stack",
            used(),
            pointer(LOAD),
            FORWARDED,
            LISTED,
        ),
        (
            "used, pointer, address",
            used(),
            pointer(ADDRESS),
            FORWARDED,
            LISTED,
        ),
        ("untouched, none", untouched(), none(), FORWARDED, FORWARDED),
        (
            "untouched, pointer",
            untouched(),
            pointer(&[]),
            UNKNOWN,
            UNKNOWN,
        ),
        ("restored, none", restored(), none(), FORWARDED, FORWARDED),
        (
            "restored, pointer",
            restored(),
            pointer(&[]),
            UNKNOWN,
            UNKNOWN,
        ),
    ] {
        let functions = [
            caller,
            callee,
            // sub rsp, 8; mov rax, [rip + 0x100000]; call rax; add rsp, 8; ret
            vec![
                Code(&[0x48, 0x83, 0xec, 8, 0x48, 0x8b, 0x05, 0, 0, 0x10, 0]),
                Code(&[0xff, 0xd0, 0x48, 0x83, 0xc4, 8, 0xc3]),
            ],
            // xor edi, edi; mov eax, 1; ret
            vec![Code(&[0x31, 0xff, 0xb8, 1, 0, 0, 0, 0xc3])],
        ];
        let (bytes, starts) = image_of(&functions);
        let fixture = Fixture::build_with_bytes(&bytes);
        let earlier = plan_of_026(&fixture.root, &fixture.binary_id)?;
        let plans = [(fixture.prepare().sweep_id, now), (earlier, before)];
        assert_ne!(plans[0].0, plans[1].0, "{name}");
        for (plan, expected) in plans {
            let (_, text) = swept(&fixture, &plan, starts[0])?;
            let (_, rest) = text.rsplit_once("switch_fn").unwrap();
            assert_eq!(rest.split_once(';').unwrap().0, expected, "{name}: {text}");
        }
    }
    Ok(())
}
