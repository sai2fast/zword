//! The addresses of many ranges, for many lookups.

use std::ops::Range;

/// A set of addresses. A file can declare thousands of segments, so a lookup
/// for each word or instruction must not walk them all.
pub(crate) struct AddressRanges(Vec<Range<u64>>);

impl AddressRanges {
    /// The addresses in any of `ranges`.
    pub(crate) fn new(mut ranges: Vec<Range<u64>>) -> Self {
        ranges.sort_unstable_by_key(|range| (range.start, range.end));
        let mut covered = 0;
        ranges.retain_mut(|range| {
            range.start = range.start.max(covered);
            covered = covered.max(range.end);
            range.start < range.end
        });
        Self(ranges)
    }

    pub(crate) fn contains(&self, address: u64) -> bool {
        // Most words of a file are no address in it.
        let [first, .., last] = &self.0[..] else {
            return self.0.iter().any(|range| range.contains(&address));
        };
        if !(first.start..last.end).contains(&address) {
            return false;
        }
        let next = self.0.partition_point(|range| range.end <= address);
        self.0
            .get(next)
            .is_some_and(|range| range.contains(&address))
    }

    /// The set as sorted ranges that share no address. Two that touch stay
    /// apart, so each lies in one of the ranges the set was made of.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &Range<u64>> {
        self.0.iter()
    }

    /// How many addresses the set holds.
    pub(crate) fn size(&self) -> u64 {
        self.iter().map(|range| range.end - range.start).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::AddressRanges;

    #[test]
    fn a_set_holds_the_addresses_of_its_ranges() {
        // Unsorted, nested, overlapping, touching, empty and apart.
        let ranges = vec![40..50, 10..30, 12..14, 20..35, 35..37, 38..38, 60..61];
        let set = AddressRanges::new(ranges.clone());
        for address in 0..70 {
            let held = ranges.iter().any(|range| range.contains(&address));
            assert_eq!(set.contains(address), held, "{address}");
        }
        let parts: Vec<_> = set.iter().cloned().collect();
        assert_eq!(parts, [10..30, 30..35, 35..37, 40..50, 60..61]);
        assert_eq!(set.size(), 38);
        assert!(!AddressRanges::new(Vec::new()).contains(0));
    }

    #[test]
    fn a_range_may_end_at_the_last_address() {
        let set = AddressRanges::new(vec![0..1, u64::MAX - 1..u64::MAX]);
        assert!(set.contains(0));
        assert!(set.contains(u64::MAX - 1));
        assert!(!set.contains(u64::MAX));
    }
}
