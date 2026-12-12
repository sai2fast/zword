//! The hasher for the maps the pipeline keys by its own identifiers.
//!
//! Values, blocks, instructions, origins, variables and tree nodes are
//! numbered densely from zero as a function is built: the input chooses how
//! many there are, not which numbers they get. Hashing such a key with the
//! default SipHash costs more than the lookup it serves, so these maps use
//! one multiply per word instead: the crate's [`FastHashMap`] hasher, whose
//! rotate, exclusive-or and multiply step is the one these maps need. Maps
//! keyed by addresses, constants or names read from the input keep the
//! default hasher where crafted collisions could make them quadratic.
//!
//! No result may depend on the order a map of either kind is walked in.
//!
//! [`FastHashMap`]: crate::fast_hash::FastHashMap

/// A map keyed by identifiers the pipeline numbered itself.
pub type IdMap<K, V> = crate::fast_hash::FastHashMap<K, V>;
/// A set of identifiers the pipeline numbered itself.
pub type IdSet<K> = crate::fast_hash::FastHashSet<K>;
