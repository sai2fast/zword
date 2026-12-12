//! Bind an ABIInternal interface entry to both the interface signature
//! and the concrete method's Ifn. All offsets are local to one Go module.
use super::GoFunction;

struct Types<'a> {
    base: u64,
    data: &'a [u8],
    text: u64,
}

fn word(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..)?.get(..8)?.try_into().ok()?))
}

fn offset(b: &[u8], at: usize) -> Option<usize> {
    usize::try_from(i32::from_le_bytes(b.get(at..)?.get(..4)?.try_into().ok()?)).ok()
}

fn count(b: &[u8], at: usize) -> Option<usize> {
    Some(usize::from(u16::from_le_bytes(
        b.get(at..)?.get(..2)?.try_into().ok()?,
    )))
}

impl<'a> Types<'a> {
    fn at(&self, addr: u64) -> Option<&'a [u8]> {
        self.data
            .get(usize::try_from(addr.checked_sub(self.base)?).ok()?..)
    }

    fn slice(&self, b: &[u8], at: usize, stride: usize) -> Option<&'a [u8]> {
        let n = word(b, at + 8)?;
        if n == 0 || n > 1024 || n != word(b, at + 16)? {
            return None;
        }
        self.at(word(b, at)?)?
            .get(..usize::try_from(n).ok()? * stride)
    }

    fn method(
        &self,
        tab: &[u8],
        method: &[u8],
        f: &GoFunction,
        size: u8,
        trace: &[u8],
    ) -> Option<usize> {
        let receiver = self.at(word(tab, 8)?)?;
        if tab.get(16..20)? != receiver.get(16..20)? || receiver.get(20)? & 1 == 0 {
            return None;
        }
        // Direct function value, or a pointer wrapper around an indirect
        // slice or struct. Never treat a generic dictionary as a receiver.
        // Go moved DirectIface from Kind to TFlag. The other accepted
        // receiver types require an indirect interface and FuncIDWrapper.
        const WRAPPER: u8 = 23;
        let uncommon = match (*receiver.get(23)?, receiver.get(20)? & 32) {
            (0x33, 0) | (19, 32)
                if word(receiver, 0)? == 8 && word(receiver, 8)? == 8 && f.func_id == 0 =>
            {
                56
            }
            (23, 0) if word(receiver, 0)? == 24 && f.func_id == WRAPPER => 56,
            (25, 0) if word(receiver, 0)? > 8 && f.func_id == WRAPPER => 80,
            _ => return None,
        };
        let name = self.data.get(offset(method, 0)?..)?;
        let len = usize::from(*name.get(1)?);
        if !(1..128).contains(&len) {
            return None;
        }
        let suffix = f
            .name
            .as_deref()?
            .as_bytes()
            .strip_suffix(name.get(2..2 + len)?)?;
        if !suffix.ends_with(b".") {
            return None;
        }
        let extra = receiver.get(uncommon..)?;
        let n = count(extra, 4)?;
        if n > 256 {
            return None;
        }
        let methods = extra.get(offset(extra, 8)?..)?.get(..n * 16)?;
        let mut matched = methods
            .as_chunks::<16>()
            .0
            .iter()
            .filter(|m| m.starts_with(method));
        let m = matched.next()?;
        if matched.next().is_some() || self.text.checked_add(offset(m, 8)? as u64)? != f.address {
            return None;
        }
        let signature = self.data.get(offset(method, 4)?..)?;
        if signature.get(23)? & 31 != 19 || count(signature, 48)? != 1 || count(signature, 50)? != 1
        {
            return None;
        }
        let first = if signature.get(20)? & 1 != 0 { 72 } else { 56 };
        let id = word(signature, first)?;
        if word(signature, first + 8)? != id {
            return None;
        }
        let arg = self.at(id)?;
        if word(arg, 0)? != u64::from(size) || *arg.get(23)? != 25 {
            return None;
        }
        // Recreate EmitArgInfo including the compiler's ten-component
        // limit. A limit marker is not a license to accept a short read.
        let mut cursor = Trace {
            rest: trace,
            words: 1,
            budget: 64,
        };
        self.fields(arg, 0, 1, &mut cursor)?;
        (cursor.words > 10 && cursor.rest.first() == Some(&0xff))
            .then_some(trace.len() - cursor.rest.len() + 1)
    }

    fn fields(&self, ty: &[u8], base: u8, depth: u8, trace: &mut Trace<'_>) -> Option<()> {
        if depth > 3 {
            return None;
        }
        let mut end = 0;
        // A nested aggregate reached after the trace limit still has
        // to contain integer components, but emits no delimiters.
        let visible = trace.words < 10;
        let mut stopped = !visible;
        for field in self.slice(ty, 56, 24)?.as_chunks::<24>().0 {
            trace.budget = trace.budget.checked_sub(1)?;
            let child = self.at(word(field, 8)?)?;
            let off = word(field, 16)?;
            let size = word(child, 0)?;
            if off < end || size == 0 {
                return None;
            }
            end = off.checked_add(size)?;
            if end > word(ty, 0)? {
                return None;
            }
            let at = base.checked_add(u8::try_from(off).ok()?)?;
            if !stopped && trace.words >= 10 {
                trace.take(0xfc)?;
                stopped = true;
            }
            let kind = *child.get(23)? & 31;
            match kind {
                25 => {
                    if !stopped {
                        trace.take(0xfe)?;
                    }
                    self.fields(child, at, depth + 1, trace)?;
                }
                20 | 24 if size == 16 => trace.aggregate(at, 2)?,
                23 if size == 24 => trace.aggregate(at, 3)?,
                1 | 3 | 8 if size == 1 => trace.scalar(at, 1)?,
                4 | 9 if size == 2 => trace.scalar(at, 2)?,
                5 | 10 if size == 4 => trace.scalar(at, 4)?,
                2 | 6 | 7 | 11 | 12 | 18 | 19 | 21 | 22 | 26 if size == 8 => {
                    trace.scalar(at, 8)?;
                }
                _ => return None,
            }
        }
        if visible {
            trace.take(0xfd)?;
        }
        Some(())
    }
}

struct Trace<'a> {
    rest: &'a [u8],
    words: u8,
    budget: u8,
}

impl Trace<'_> {
    fn take(&mut self, b: u8) -> Option<()> {
        self.rest = self.rest.strip_prefix(&[b])?;
        Some(())
    }
    fn scalar(&mut self, at: u8, size: u8) -> Option<()> {
        if self.words < 10 {
            self.take(at)?;
            self.take(size)?;
        }
        self.words = self.words.checked_add(1)?;
        Some(())
    }
    fn aggregate(&mut self, at: u8, words: u8) -> Option<()> {
        if self.words >= 10 {
            self.words = self.words.checked_add(words)?;
            return Some(());
        }
        self.take(0xfe)?;
        for i in 0..words {
            if self.words >= 10 {
                self.take(0xfc)?;
                self.words += words - i;
                break;
            }
            self.scalar(at.checked_add(i * 8)?, 8)?;
        }
        self.take(0xfd)
    }
}

pub(crate) fn resolve(
    entries: &mut [GoFunction],
    pcln: &[u8],
    trace: &super::TraceData<'_>,
    base: u64,
    data: &[u8],
    text: u64,
    links: &[u8],
) -> Option<()> {
    let types = Types { base, data, text };
    // Keep only the few candidate indices and a borrowed descriptor.
    // Deferring publication until the scan ends rejects conflicting
    // bindings and exhausted budgets without a full per-PC index.
    let mut candidates = Vec::new();
    let legacy = trace.legacy();
    for (index, f) in entries.iter().enumerate() {
        if let Some((size, args)) = f.stack_candidate(pcln, &legacy) {
            if candidates.len() == 256 {
                return None;
            }
            candidates.push((index, size, args, None));
        }
    }
    let mut left = 131072usize;
    let (tables, []) = links.as_chunks::<8>() else {
        return None;
    };
    for link in tables {
        let tab = types.at(word(link, 0)?)?;
        let interface = types.at(word(tab, 0)?)?;
        if *interface.get(23)? != 20 || word(interface, 0)? != 16 {
            return None;
        }
        let methods = types.slice(interface, 56, 8)?;
        left = left.checked_sub(methods.len() / 8)?;
        for (i, method) in methods.as_chunks::<8>().0.iter().enumerate() {
            let pc = word(tab, 24 + i * 8)?;
            if let Ok(j) = candidates.binary_search_by_key(&pc, |c| entries[c.0].address) {
                let binding = &mut candidates[j].3;
                // Even a second entry of the same size need not be the same type.
                *binding = Some(if binding.is_none() {
                    Some((tab, method))
                } else {
                    None
                });
            }
        }
    }
    for (index, size, args, binding) in candidates {
        if let Some(Some((tab, method))) = binding
            && let Some(consumed) = types.method(tab, method, &entries[index], size, args)
        {
            entries[index].legacy_stack_pair = Some(size);
            // Both views start at the same slot. Include the terminator
            // in the length check without repeating the descriptor walk.
            if entries[index]
                .stack_candidate(pcln, trace)
                .is_some_and(|(_, record)| record.len() >= consumed)
            {
                entries[index].stack_pair = Some(size);
            }
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn go_frame_needs_both_method_bindings_and_the_exact_compiler_trace() {
        let mut data = [0u8; 1024];
        // A named function receiver, an interface with one method and
        // one struct of ten uint64 fields passed in both directions.
        let mut put = |at: usize, n: u64| data[at..at + 8].copy_from_slice(&n.to_le_bytes());
        put(0, 64);
        put(8, 160);
        put(24, 0x1040);
        put(64, 16);
        put(64 + 56, 144);
        put(64 + 64, 1);
        put(64 + 72, 1);
        put(144, (288 << 32) | 264);
        put(160, 8);
        put(168, 8);
        put(216 + 8, 16);
        put(232, (288 << 32) | 264);
        put(240, 0x40);
        put(288 + 56, 384);
        put(288 + 64, 384);
        put(384, 80);
        put(384 + 56, 480);
        put(384 + 64, 10);
        put(384 + 72, 10);
        for i in 0..10 {
            put(480 + i * 24 + 8, 736);
            put(480 + i * 24 + 16, (i * 8) as u64);
        }
        put(736, 8);
        data[64 + 23] = 20;
        data[160 + 20] = 1;
        data[160 + 23] = 0x33;
        data[216 + 4] = 1;
        data[264..267].copy_from_slice(&[0, 1, b'M']);
        data[288 + 23] = 0x33;
        data[288 + 48] = 1;
        data[288 + 50] = 1;
        data[384 + 23] = 25;
        data[736 + 23] = 11;
        let mut pcln = [0; 68];
        pcln[43] = 6;
        let args = [
            160, 8, 0xfe, 0, 8, 8, 8, 16, 8, 24, 8, 32, 8, 40, 8, 48, 8, 56, 8, 64, 8, 0xfc, 0xfd,
            0xff,
        ];
        let check = |data: &[u8], args: &[u8], links: &[u8], name: &str| {
            let mut rows = [GoFunction {
                address: 0x1040,
                end: 0x1080,
                table_offset: 0,
                name: Some(name.to_owned()),
                func_id: 0,
                func_id_offset: 40,
                flag: 0,
                flag_offset: 41,
                args_size: Some(168),
                args_size_offset: 8,
                defer_return: None,
                arg_liveness: None,
                input_groups: None,
                stack_pair: None,
                legacy_groups: None,
                legacy_stack_pair: None,
            }];
            let trace = super::super::TraceData::new(&rows, &pcln, args);
            resolve(&mut rows, &pcln, &trace, 0, data, 0x1000, links);
            if let Some(size) = rows[0].stack_pair {
                let mut adjacent = pcln;
                adjacent[44] = u8::try_from(args.len() - 1).unwrap();
                rows[0].stack_pair = None;
                rows[0].legacy_stack_pair = None;
                let bounds = super::super::TraceData::new(&rows, &adjacent, args);
                resolve(&mut rows, &adjacent, &bounds, 0, data, 0x1000, links);
                assert_eq!(rows[0].legacy_stack_pair, Some(size));
                assert_eq!(rows[0].stack_pair, None);
                return Some(size);
            }
            rows[0].stack_pair
        };
        assert_eq!(check(&data, &args, &[0; 8], "p.T.M"), Some(80));
        data[160 + 23] = 19;
        assert_eq!(check(&data, &args, &[0; 8], "p.T.M"), None);
        data[160 + 20] |= 32;
        assert_eq!(check(&data, &args, &[0; 8], "p.T.M"), Some(80));
        for len in 0..args.len() {
            assert_eq!(check(&data, &args[..len], &[0; 8], "p.T.M"), None);
        }
        for links in [&[][..], &[0; 16], &[255; 8]] {
            assert_eq!(check(&data, &args, links, "p.T.M"), None);
        }
        assert_eq!(check(&data, &args, &[0; 8], "p.T[int].M"), None);
        assert_eq!(check(&data, &args, &[0; 8], "p.T.N"), None);
        for at in [
            16,
            24,
            144,
            232,
            240,
            288 + 50,
            288 + 64,
            384,
            480 + 16,
            736 + 23,
        ] {
            let mut conflict = data;
            conflict[at] ^= 1;
            assert_eq!(check(&conflict, &args, &[0; 8], "p.T.M"), None, "{at}");
        }
    }
}
