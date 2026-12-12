//! Names of the PLT stubs of an ELF image's own exports (issue #25).
//!
//! An ELF shared object calls its own default-visibility functions through
//! the PLT, like an import: the stub jumps through a slot whose relocation
//! names a symbol the same object defines. The callee table names a stub
//! after an import only, so such a call printed as `sub_<stub>(...)` beside
//! `malloc(...)` and `strdup(...)`.
//!
//! The graph of a function says which of its direct calls and jumps go to
//! such a stub (`analysis::PLT_EXPORT_WARNING_PREFIX`: the stub's jump and
//! the relocation are observed, and the symbol's definition in the image).
//! [`ElfPltExports`] shows the call under the symbol's name. The call is a
//! call to the symbol: where the symbol has default visibility, another
//! object's definition may answer it at run time, and the graph's evidence
//! says so.
//!
//! Only graphs made under `AnalysisProfile::Current` for ELF x86-64 and
//! AArch64 carry that evidence (sweep profiles v132 and v133, one-function
//! commands), so every earlier sweep keeps its text byte for byte.

use super::calls::{Callee, CalleeSource, ObjcArcRegister, Pe32ImportThunk, Prototype, Start};
use super::profile::SemanticProfile;
use crate::analysis::FunctionGraph;
use crate::ir::CallConvention;

/// A callee source that also names the PLT stubs of the image's own
/// exports that the graph's evidence lists. An address the inner source
/// already names keeps its name.
pub(crate) struct ElfPltExports<'a> {
    inner: &'a dyn CalleeSource,
    /// Older rows omitted these queries even for unrelated local calls.
    proofs: Option<&'a dyn CalleeSource>,
    /// `(stub, symbol)` in stub order.
    stubs: Vec<(u64, String)>,
}

impl<'a> ElfPltExports<'a> {
    /// The wrapper, for a graph with evidence of such stubs.
    #[cfg(test)]
    pub(crate) fn for_graph(graph: &FunctionGraph, inner: &'a dyn CalleeSource) -> Option<Self> {
        Self::for_profile(graph, inner, super::profile::current())
    }

    pub(crate) fn for_profile(
        graph: &FunctionGraph,
        inner: &'a dyn CalleeSource,
        profile: &SemanticProfile,
    ) -> Option<Self> {
        // The owned pipeline drops the graph before the last name lookup.
        let mut stubs: Vec<(u64, String)> = graph
            .warnings
            .iter()
            .filter_map(|warning| crate::analysis::parse_plt_export(warning))
            .map(|export| (export.stub, export.name.to_owned()))
            .collect();
        stubs.sort();
        stubs.dedup_by_key(|stub| stub.0);
        let proofs = profile.has_call_proofs().then_some(inner);
        (!stubs.is_empty()).then_some(Self {
            inner,
            proofs,
            stubs,
        })
    }

    /// The symbol of the stub at `address`, when the inner source gives
    /// the address no name of its own.
    fn export(&self, address: u64) -> Option<&str> {
        let index = self
            .stubs
            .binary_search_by_key(&address, |stub| stub.0)
            .ok()?;
        if self.inner.name(address).is_some() || self.inner.inferred_name(address).is_some() {
            return None;
        }
        Some(&self.stubs[index].1)
    }
}

impl CalleeSource for ElfPltExports<'_> {
    fn is_import_stub(&self, address: u64) -> bool {
        self.export(address).is_none() && self.inner.is_import_stub(address)
    }

    fn arm32_vfp_arguments(&self) -> bool {
        self.inner.arm32_vfp_arguments()
    }

    fn name(&self, address: u64) -> Option<String> {
        self.inner
            .name(address)
            .or_else(|| self.export(address).map(str::to_owned))
    }

    fn inferred_name(&self, address: u64) -> Option<String> {
        self.inner.inferred_name(address)
    }

    fn slot_name(&self, slot: u64) -> Option<String> {
        self.inner.slot_name(slot)
    }

    fn guard_dispatch_start(&self, address: u64) -> bool {
        self.inner.guard_dispatch_start(address)
    }

    fn guard_dispatch_slot(&self, slot: u64) -> bool {
        self.inner.guard_dispatch_slot(slot)
    }

    fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
        self.inner.pe32_import_thunk(address)
    }

    fn darwin_stack_check_slot(&self, slot: u64) -> bool {
        self.inner.darwin_stack_check_slot(slot)
    }

    fn name_evidence(&self, address: u64) -> Option<String> {
        self.inner.name_evidence(address)
    }

    fn defined_name(&self, address: u64) -> Option<String> {
        // A stub's name is the symbol's, not the stub's own.
        self.inner.defined_name(address)
    }

    fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
        self.inner.delay_target(merge, row)
    }

    fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
        self.inner.delay_thunk(entry)
    }

    fn data_slot_name(&self, slot: u64) -> Option<String> {
        self.inner.data_slot_name(slot)
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        self.inner.prototype(callee)
    }

    fn returns_void(&self, callee: &Callee<'_>) -> bool {
        self.inner.returns_void(callee)
    }

    fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
        self.inner.objc_arc_register(address)
    }

    fn start(&self, address: u64) -> Option<Start> {
        self.inner
            .start(address)
            .or_else(|| self.export(address).map(|_| Start::Function))
    }

    fn objc_selector(&self, slot: u64) -> Option<String> {
        self.inner.objc_selector(slot)
    }

    fn objc_class_ref(&self, slot: u64) -> Option<String> {
        self.inner.objc_class_ref(slot)
    }

    fn argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
        self.inner.argument_reads(address, convention)
    }

    // Keep the address queried. A warning names a symbol but cannot bind
    // its stub to the image's definition. Only the inner source can do so.
    fn strict_shown_arity(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::callee_reads::CalleeArity> {
        self.proofs?.strict_shown_arity(address, convention)
    }

    fn input_arity(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::callee_reads::CalleeArity> {
        self.proofs?.input_arity(address, convention)
    }

    fn go_spilled_inputs(&self, address: u64) -> Option<u8> {
        self.proofs?.go_spilled_inputs(address)
    }

    fn go_area_words(&self, address: u64) -> Option<u8> {
        self.proofs?.go_area_words(address)
    }

    fn go_frame(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
        self.proofs?.go_frame(address)
    }

    fn go_frame_with_padding(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
        self.proofs?.go_frame_with_padding(address)
    }

    fn go_frame_with_aligned_restart(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
        self.proofs?.go_frame_with_aligned_restart(address)
    }

    fn go_input_groups(&self, address: u64) -> Option<crate::go_pclntab::GoGroups> {
        self.proofs?.go_input_groups(address)
    }

    fn go_frame_with_flat_traces(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
        self.proofs?.go_frame_with_flat_traces(address)
    }

    fn go_frame_with_provenance(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
        self.proofs?.go_frame_with_provenance(address)
    }

    fn go_flat_groups(&self, address: u64) -> Option<crate::go_pclntab::GoGroups> {
        self.proofs?.go_flat_groups(address)
    }

    fn go_bounded_groups(&self, address: u64) -> Option<crate::go_pclntab::GoGroups> {
        self.proofs?.go_bounded_groups(address)
    }

    fn go_bounded_frame(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
        self.proofs?.go_bounded_frame(address)
    }

    fn local_plt_target(&self, address: u64) -> Option<u64> {
        self.proofs?.local_plt_target(address)
    }

    fn callee_preserved(
        &self,
        address: u64,
        abi: crate::callee_effects::PreservedAbi,
        wanted: u64,
    ) -> u64 {
        self.proofs
            .map_or(0, |source| source.callee_preserved(address, abi, wanted))
    }

    fn body_signature(
        &self,
        address: u64,
        profile: &'static SemanticProfile,
    ) -> Option<std::sync::Arc<super::library_types::BodySignature>> {
        self.inner.body_signature(address, profile)
    }

    fn unread_result(
        &self,
        address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result(address)
    }

    fn string_at(&self, address: u64) -> Option<(String, bool)> {
        self.inner.string_at(address)
    }

    fn data_name(&self, address: u64) -> Option<String> {
        self.inner.data_name(address)
    }

    fn function_start(&self, address: u64) -> Option<(String, bool)> {
        self.inner.function_start(address)
    }

    fn constant_literals(&self) -> Option<&dyn super::literals::LiteralSource> {
        self.inner.constant_literals()
    }

    fn address_name(&self, address: u64) -> Option<super::names::AddressName> {
        self.inner.address_name(address)
    }

    fn resource_note(&self, query: u64) -> Option<String> {
        self.inner.resource_note(query)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, BoundaryConfidence, Limits};
    use crate::decompile::calls::NoCallees;

    pub(crate) fn listed_export() -> FunctionGraph {
        graph(&[
            "plt export: stub 0x1060 jumps through slot 0x4008, bound to the symbol \
                release, which this image defines at 0x1090; another definition may answer",
        ])
    }

    fn graph(warnings: &[&str]) -> FunctionGraph {
        FunctionGraph {
            schema_version: 2,
            stage: "reachable_disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x10c0,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 0,
            blocks: Vec::new(),
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: warnings.iter().map(|text| (*text).to_owned()).collect(),
        }
    }

    /// A source that names 0x1050 itself.
    struct Named;

    impl CalleeSource for Named {
        fn name(&self, address: u64) -> Option<String> {
            (address == 0x1050).then(|| "malloc".to_owned())
        }
    }

    #[test]
    fn a_stub_the_graph_lists_takes_the_symbol_name_and_nothing_else_changes() {
        let evidence = "plt export: stub 0x1060 jumps through slot 0x4008, bound to the symbol \
                        obj_release, which this image defines at 0x1090; the call is a call to \
                        the symbol: another object's definition may answer it at run time";
        let listed = graph(&[
            "unresolved indirect call at 0x10d0",
            evidence,
            // The inner source's own name wins over the evidence.
            "plt export: stub 0x1050 jumps through slot 0x4000, bound to the symbol other, \
             which this image defines at 0x2000; the symbol's visibility binds the call to \
             that definition",
        ]);
        let names = ElfPltExports::for_graph(&listed, &Named).expect("the graph has evidence");
        assert_eq!(names.name(0x1060).as_deref(), Some("obj_release"));
        assert_eq!(names.start(0x1060), Some(Start::Function));
        assert_eq!(names.defined_name(0x1060), None);
        assert_eq!(names.prototype(&Callee::Address(0x1060)), None);
        assert_eq!(names.name(0x1050).as_deref(), Some("malloc"));
        assert_eq!(names.name(0x1090), None);
        assert_eq!(names.start(0x1090), None);
        // A graph without the evidence gets no wrapper: every earlier
        // sweep's graph, whatever profile renders it.
        assert!(ElfPltExports::for_graph(&graph(&[]), &NoCallees).is_none());
        assert!(
            ElfPltExports::for_graph(&graph(&["noreturn: call at 0x10d0 to 0x1060"]), &NoCallees)
                .is_none()
        );
        let parsed = crate::analysis::parse_plt_export(evidence).unwrap();
        assert_eq!(
            (parsed.stub, parsed.slot, parsed.name, parsed.definition),
            (0x1060, 0x4008, "obj_release", 0x1090)
        );
    }

    /// Only `AnalysisProfile::Current` graphs carry the evidence, on both
    /// architectures: the profiles of sweeps v130 and v131 and of every
    /// earlier sweep analyze the same function without it, so their text
    /// keeps `sub_<stub>`.
    #[test]
    fn only_current_graphs_carry_the_evidence() {
        use crate::analysis::{AnalysisProfile, analyze_function_with_profile};
        use crate::strings::{fixtures, import_fixture};

        // `obj_new` of the fixtures of issue #25, its stub, slot and the
        // definition of `obj_release`.
        let cases: [(&str, &[u8], u64, u64, u64, u64); 2] = [
            (
                "x64",
                include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/elf_plt/libplt-gcc-O2.x64.so"
                )),
                0x10d0,
                0x1060,
                0x4008,
                0x1090,
            ),
            (
                "a64",
                include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/elf_plt/libplt-clang-O2.a64.so"
                )),
                0x103bc,
                0x10480,
                0x30598,
                0x10378,
            ),
        ];
        for (name, bytes, obj_new, stub, slot, definition) in cases {
            let root = fixtures::Scratch::new(&format!("plt-export-profiles-{name}"));
            let binary_id = import_fixture(&root.0, bytes);
            let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
            let image = crate::image::Image::open(&snapshot).unwrap();
            let exports = |profile| -> Vec<(u64, u64, String, u64)> {
                let graph = analyze_function_with_profile(
                    &image,
                    obj_new,
                    Limits {
                        max_instructions: 256,
                        max_blocks: 64,
                    },
                    profile,
                    None,
                )
                .unwrap();
                graph
                    .warnings
                    .iter()
                    .filter_map(|warning| crate::analysis::parse_plt_export(warning))
                    .map(|export| {
                        (
                            export.stub,
                            export.slot,
                            export.name.to_owned(),
                            export.definition,
                        )
                    })
                    .collect()
            };
            assert_eq!(
                exports(AnalysisProfile::Current),
                [(stub, slot, "obj_release".to_owned(), definition)],
                "{name}"
            );
            for earlier in [
                AnalysisProfile::PreElfPltExports,
                AnalysisProfile::PreXbeKernelImports,
                AnalysisProfile::PrePeUnwindInCode,
            ] {
                assert!(exports(earlier).is_empty(), "{name}");
            }
        }
    }
}
