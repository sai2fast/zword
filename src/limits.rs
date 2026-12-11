//! Bounds on what an analysis keeps that more than one module checks. They are
//! constants, not settings: the store validates records against them, so a
//! process that read a different value would reject records another wrote.

/// The call targets one function may record.
pub(crate) const CALL_TARGET_LIMIT: usize = 65_536;

/// The import slots the PE import index keeps.
pub(crate) const IMPORT_SLOT_LIMIT: usize = 65_536;
