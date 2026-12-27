//! Verified cross-image provider bindings for a dyld shared-cache view.
//!
//! A raw cross-image symbol name (`image!symbol`) is useful for display, but
//! applying library prototypes, void-return rules, noreturn stops, or Darwin
//! stack-canary folding requires stronger proof:
//!
//! 1. Every stub hop uses a verified slide-info pointer (never `not_a_fixup`
//!    or `no_slide_info`) and ends at offset 0 of an observed regular export
//!    with no resolution issues.
//! 2. The target image's install name uniquely identifies it in the cache
//!    inventory, its export trie was read completely, and any export aliases
//!    at that address are mutually compatible.
//! 3. A bounded walk of the selected image's own `LC_LOAD_DYLIB`,
//!    `LC_REEXPORT_DYLIB`, and `LC_LOAD_UPWARD_DYLIB` graph reaches the
//!    exporting image (or a re-exporting umbrella) through a unique shortest
//!    provider whose symbol agrees across all routes.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use super::CacheAware;

const LIBSYSTEM: &str = "/usr/lib/libSystem.B.dylib";

/// Each hop keeps the name as it is known in the exporting image.
/// The transfer is keyed separately from the ultimate function entry.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Binding {
    pub(crate) provider: String,
    pub(crate) raw: String,
    pub(crate) aliases: Vec<String>,
    pub(crate) path: Vec<String>,
    pub(crate) selector: Option<String>,
    pub(crate) entry: u64,
}

/// Raw bytes can coincide with an export address even if slide info does not
/// identify the slot as a pointer. Keep that name as a display lead while
/// withholding its prototype and control-flow effects.
fn unverified_slot(target: &crate::dyld_code::ResolvedTarget) -> bool {
    target.hops.iter().any(|hop| {
        matches!(
            hop.pointer_provenance.as_deref(),
            Some("not_a_fixup" | "no_slide_info")
        )
    })
}

impl CacheAware {
    /// Resolve and cache the verified cross-image provider binding for `target`.
    pub(crate) fn binding(&self, target: u64) -> Option<Binding> {
        if self.layout.contains(target) && !crate::dyld_code::is_stub_section(&self.layout, target)
        {
            return None;
        }
        if let Some(answer) = self.bindings.lock().ok()?.get(&target) {
            return answer.clone();
        }
        let answer = self.resolve_binding(target);
        let mut known = self.bindings.lock().ok()?;
        if known.len() < super::MAX_FOREIGN_TARGETS {
            known.insert(target, answer.clone());
        }
        answer
    }

    fn resolve_binding(&self, target: u64) -> Option<Binding> {
        let dest = crate::dyld_code::resolve_target(&self.files, target).ok()?;
        if dest.offset != 0 || dest.evidence != "observed" || !dest.issues.is_empty() {
            return None;
        }
        if unverified_slot(&dest) {
            return None;
        }
        let index = dest.image_index?;
        let image = self.files.layout(index).ok()?;
        let install = image.install_name.as_deref()?;
        let entry = dest.final_address;
        let all = self.files.inventory().ok()?;
        let exact = self.image_indices.get_or_init(|| {
            let mut exact = BTreeMap::new();
            for item in all.iter() {
                if let Some(name) = item.path.as_deref() {
                    exact
                        .entry(name.to_owned())
                        .and_modify(|v| *v = None)
                        .or_insert(Some(item.index));
                }
            }
            exact
        });
        if *exact.get(install)? != Some(index) {
            return None;
        }
        let names = self.files.export_names(index).ok()?;
        if !names.complete || names.ambiguous.contains(&entry) {
            return None;
        }
        let aliases: BTreeSet<_> = std::iter::once(names.by_address.get(&entry)?.clone())
            .chain(names.aliases.get(&entry).into_iter().flatten().cloned())
            .collect();
        let canonical = aliases.first()?;
        if !aliases.iter().all(|alias| compatible(canonical, alias)) {
            return None;
        }
        let mut providers = BTreeSet::new();
        let paths = self
            .provider_paths
            .get_or_init(|| {
                let mut paths: BTreeMap<u64, Vec<Vec<String>>> = BTreeMap::new();
                for link in &self.layout.dylibs {
                    if !matches!(link.command, "load" | "reexport" | "upward") {
                        continue;
                    }
                    let mut seen = BTreeSet::new();
                    let mut pending = vec![vec![link.name.clone()]];
                    while let Some(path) = pending.pop() {
                        let name = path.last()?;
                        let Some(Some(lib)) = exact.get(name) else {
                            continue;
                        };
                        if !seen.insert(*lib) {
                            continue;
                        }
                        if seen.len() > 128 || path.len() > 12 || paths.len() > 512 {
                            return None;
                        }
                        let Ok(layout) = self.files.layout(*lib) else {
                            continue;
                        };
                        if layout.install_name.as_ref() != Some(name) {
                            continue;
                        }
                        for next in layout.dylibs.iter().filter(|d| d.command == "reexport") {
                            if pending.len() >= 128 {
                                return None;
                            }
                            let mut via = path.clone();
                            via.push(next.name.clone());
                            pending.push(via);
                        }
                        paths.entry(*lib).or_default().push(path);
                    }
                }
                Some(paths)
            })
            .as_ref()?;
        for (&owner, routes) in paths {
            if owner == index {
                for path in routes {
                    for alias in &aliases {
                        providers.insert((path.first()?.clone(), alias.clone(), path.clone()));
                    }
                }
            } else if let Ok(layout) = self.files.layout(owner)
                && layout.dylibs.iter().any(|d| d.name == install)
                && let Ok(exports) = self.files.export_names(owner)
                && exports.complete
                && let Some(forwarded) = exports.forwards.get(install)
            {
                for alias in &aliases {
                    for raw in forwarded.get(alias).into_iter().flatten() {
                        for path in routes {
                            let mut via = path.clone();
                            via.push(install.to_owned());
                            providers.insert((path.first()?.clone(), raw.clone(), via));
                        }
                    }
                }
            }
        }
        // A library may be linked directly as well as through an umbrella.
        // Prefer the shortest route only when its provider is unique and every
        // discovered route agrees on compatible symbol spellings.
        let shortest = providers.iter().map(|p| p.2.len()).min()?;
        let mut direct = providers.iter().filter(|p| p.2.len() == shortest);
        let (provider, raw, path) = direct.next()?.clone();
        if direct.any(|p| p.0 != provider) {
            return None;
        }
        if providers
            .iter()
            .any(|(_, symbol, _)| !compatible(&raw, symbol))
        {
            return None;
        }
        Some(Binding {
            provider,
            raw,
            path,
            entry,
            aliases: aliases.into_iter().collect(),
            selector: dest.selector,
        })
    }

    /// A stack guard is data, so the text-only address index cannot resolve it.
    /// Verify a unique regular non-code `___stack_chk_guard` export of
    /// `/usr/lib/libSystem.B.dylib` (or one of its re-exported sub-libraries).
    pub(crate) fn is_guard(&self, target: u64) -> bool {
        *self.guard.get_or_init(|| {
            if !self
                .layout
                .dylibs
                .iter()
                .any(|d| d.name == LIBSYSTEM && d.command == "load")
            {
                return None;
            }
            let owner = self.files.select_image(LIBSYSTEM).ok()?;
            let umbrella = self.files.layout(owner.index).ok()?;
            if umbrella.install_name.as_deref() != Some(LIBSYSTEM) {
                return None;
            }
            let mut candidates = vec![owner.index];
            for link in umbrella
                .dylibs
                .iter()
                .filter(|d| d.command == "reexport")
                .take(128)
            {
                let Ok(image) = self.files.select_image(&link.name) else {
                    continue;
                };
                let Ok(layout) = self.files.layout(image.index) else {
                    continue;
                };
                if layout.install_name.as_deref() == Some(link.name.as_str())
                    && !candidates.contains(&image.index)
                {
                    candidates.push(image.index);
                }
            }
            let mut result = None;
            for image_index in candidates {
                let Ok(layout) = self.files.layout(image_index) else {
                    continue;
                };
                let Ok(names) = self.files.export_names(image_index) else {
                    continue;
                };
                if !names.complete {
                    continue;
                }
                for (&address, name) in &names.by_address {
                    if name == "___stack_chk_guard"
                        && layout.contains(address)
                        && layout.section_at(address).is_some_and(|s| !s.is_code())
                        && result.replace(address).is_some()
                    {
                        return None;
                    }
                }
            }
            result
        }) == Some(target)
    }

    /// Explain why a provider binding was withheld for an observed target.
    /// Uses the same per-image export trie that `resolve_binding` consulted.
    pub(crate) fn withheld(&self, target: &crate::dyld_code::ResolvedTarget) -> serde_json::Value {
        use serde_json::json;

        if unverified_slot(target) {
            return json!({"reason": "slot_without_slide_fixup"});
        }
        let Some(image) = target.image_index else {
            return json!({"reason": "unidentified_image"});
        };
        let Ok(exports) = self.files.export_names(image) else {
            return json!({"reason": "unavailable_exports"});
        };
        if !exports.complete {
            return json!({"reason": "partial_export_trie"});
        }
        if exports.ambiguous.contains(&target.final_address) {
            return json!({"reason": "ambiguous_or_truncated_entry"});
        }
        let Some(name) = exports.by_address.get(&target.final_address) else {
            return json!({"reason": "no_regular_export_at_entry"});
        };
        let mut aliases = BTreeSet::from([name]);
        aliases.extend(
            exports
                .aliases
                .get(&target.final_address)
                .into_iter()
                .flatten(),
        );
        let reason = if aliases.iter().any(|other| !compatible(name, other)) {
            "incompatible_export_aliases"
        } else if self.provider_paths.get().is_some_and(Option::is_none) {
            "provider_traversal_limit"
        } else {
            "no_unique_verified_provider"
        };
        json!({"reason": reason, "aliases": aliases})
    }

    /// Evidence for direct cross-image transfers on this page only, keyed by
    /// call site so shared dispatchers never conflate distinct selectors.
    pub(crate) fn page_evidence(
        &self,
        lines: &[crate::decompile::SourceLine],
    ) -> Option<serde_json::Value> {
        use serde_json::json;

        if !self.files.is_arm64() {
            return None;
        }
        let mut causes = BTreeMap::<String, usize>::new();
        let mut rows = Vec::new();
        let mut seen = BTreeSet::new();
        let (mut missing, mut unbound) = (0usize, 0usize);
        for site in lines.iter().flat_map(|line| &line.call_sites) {
            let pc = site.source.address;
            if site.indirect || site.source.size != 4 {
                continue;
            }
            let Ok(word) = u32::from_str_radix(&site.source.bytes, 16) else {
                continue;
            };
            let Some((target, _)) = crate::dyld_code::branch(word.swap_bytes(), pc) else {
                continue;
            };
            if self.layout.contains(target) || !seen.insert(pc) {
                continue;
            }
            let mut row = json!({
                "site": format!("0x{pc:x}"),
                "bytes": site.source.bytes,
                "target": format!("0x{target:x}"),
            });
            match crate::dyld_code::resolve_target(&self.files, target) {
                Ok(resolved)
                    if resolved.offset == 0
                        && resolved.evidence == "observed"
                        && resolved.symbol.is_some()
                        && resolved.issues.is_empty() =>
                {
                    if let Some(binding) = self.binding(target) {
                        row["binding"] = json!(binding);
                    } else {
                        unbound += 1;
                        let held = self.withheld(&resolved);
                        *causes
                            .entry(held["reason"].as_str().unwrap_or("unbound").to_owned())
                            .or_default() += 1;
                        row["reason"] = held["reason"].clone();
                        if let Some(aliases) = held.get("aliases") {
                            row["aliases"] = aliases.clone();
                        }
                    }
                    row["resolution"] = json!(resolved);
                }
                Ok(resolved) => {
                    missing += 1;
                    let cause = if resolved.issues.is_empty() {
                        "no_exact_entry"
                    } else {
                        "incomplete_resolution"
                    };
                    *causes.entry(cause.to_owned()).or_default() += 1;
                    row["reason"] = json!(if resolved.issues.is_empty() {
                        vec!["no exact observed entry".to_owned()]
                    } else {
                        resolved.issues
                    });
                }
                Err(error) => {
                    missing += 1;
                    *causes.entry("unavailable_evidence".to_owned()).or_default() += 1;
                    row["reason"] = json!(format!("{error:#}"));
                }
            }
            if rows.len() < 32 {
                rows.push(row);
            }
        }
        (!seen.is_empty()).then(|| {
            json!({
                "sites": seen.len(),
                "unidentified": missing,
                "unbound": unbound,
                "cause_counts": causes,
                "detail_limit": 32,
                "omitted": seen.len() - rows.len(),
                "evidence": rows,
            })
        })
    }
}

/// Symmetric compatibility relation for export aliases that share the same
/// entry address and agree on ordinary AAPCS64 argument/result contracts.
fn compatible(first: &str, second: &str) -> bool {
    first == second
        || matches!(
            (first, second),
            ("_objc_release", "_objc_release_x0")
                | ("_objc_release_x0", "_objc_release")
                | ("_objc_retain", "_objc_retain_x0")
                | ("_objc_retain_x0", "_objc_retain")
                | ("_swift_release", "_swift_release_preservemost")
                | ("_swift_release_preservemost", "_swift_release")
                | ("_swift_retain", "_swift_retain_preservemost")
                | ("_swift_retain_preservemost", "_swift_retain")
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compatible_aliases_are_symmetric_and_refuse_conflicting_entries() {
        assert!(compatible("_objc_release", "_objc_release_x0"));
        assert!(compatible("_objc_release_x0", "_objc_release"));
        assert!(compatible("_objc_retain", "_objc_retain_x0"));
        assert!(compatible("_swift_release_preservemost", "_swift_release"));
        assert!(!compatible("_objc_release", "_objc_release_x1"));
        assert!(!compatible("_swift_retain", "_swift_release"));
        assert!(!compatible("_swift_release", "_swift_releaseDirect"));
    }
}
