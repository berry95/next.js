//! Unified cell storage.
//!
//! Every task cell — whether its value type is bincode-serializable, hash-only,
//! derivable, or non-reconstructible — lives in a single `CellData` map keyed
//! by [`CellId`].

use std::{
    hash::BuildHasherDefault,
    ops::{Deref, DerefMut},
};

use auto_hash_map::{AutoMap, map::Entry};
use bincode::{
    Decode, Encode,
    error::{DecodeError, EncodeError},
};
use rustc_hash::{FxHashMap, FxHasher};
use smallvec::SmallVec;
use turbo_bincode::{
    AnyEncodeFn, TurboBincodeDecode, TurboBincodeDecoder, TurboBincodeEncode, TurboBincodeEncoder,
    impl_decode_for_turbo_bincode_decode, impl_encode_for_turbo_bincode_encode,
};
use turbo_tasks::{
    CellId, Evictability, SharedReference, ShrinkToFit, ValueTypeId, ValueTypePersistence, registry,
};

use crate::backend::storage_schema::{DropPartial, DropPartialOutcome, MergeRestore};

/// The value is stored as [`SharedReference`] rather than
/// [`TypedSharedReference`] because the `CellId` key already carries the
/// [`ValueTypeId`] — duplicating it in each map entry would waste memory.
/// Encode / decode recover the value type from the key.
/// Default inline size is 1 because this optimizes storage layout and a non-trivial number of tasks
/// have <=1 cells
type InnerMap = AutoMap<CellId, SharedReference, BuildHasherDefault<FxHasher>, 1>;

/// Map of cell id → shared reference, with bincode that filters out entries
/// whose value type has no bincode function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CellData(InnerMap);

impl CellData {
    #[cfg(test)]
    pub fn new() -> Self {
        Self::default()
    }
}

impl MergeRestore for CellData {
    type Item = (CellId, SharedReference);
    fn merge_restore(&mut self, items: impl IntoIterator<Item = Self::Item>) {
        for (k, v) in items {
            match self.entry(k) {
                Entry::Vacant(e) => {
                    e.insert(v);
                }
                Entry::Occupied(_e) => {
                    // Residue exists for this CellId. Keep it; the in-memory
                    // value is more authoritative than the decoded one.
                    debug_assert!(
                        !matches!(
                            registry::get_value_type(k.type_id).evictability,
                            Evictability::Always,
                        ),
                        "Found an evictable cell in a task we are restoring into: {}",
                        registry::get_value_type(k.type_id).ty.name,
                    );
                }
            }
        }
    }
}

impl DropPartial for CellData {
    /// Drop cells whose value type is freely evictable, retain those that
    /// are not. Called by the macro-generated `TaskStorage::drop_partial`
    /// on the data-eviction path.
    ///
    /// Dropped (`Evictability::Always`): persistable cells (restored from
    /// disk on next access), skip cells (re-derived by re-running the task),
    /// and hash-only cells (re-derived; hash gates spurious invalidation).
    ///
    /// Retained:
    /// - `Evictability::Expensive` — re-derivation is non-trivial, prefer keeping in memory.
    /// - `Evictability::Never` — value type holds session-scoped state that must not leave memory
    ///   (`State<>` cells, file watchers, worker pools).
    fn drop_partial(&mut self) -> DropPartialOutcome {
        self.0.retain(
            |cell_id, _| match registry::get_value_type(cell_id.type_id).evictability {
                Evictability::Always => false,
                Evictability::Expensive | Evictability::Never => true,
            },
        );
        if self.0.is_empty() {
            return DropPartialOutcome::Empty;
        }
        self.shrink_to_fit();
        DropPartialOutcome::HasResidue
    }
}

impl IntoIterator for CellData {
    type Item = (CellId, SharedReference);
    type IntoIter = <InnerMap as IntoIterator>::IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl Deref for CellData {
    type Target = InnerMap;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for CellData {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl ShrinkToFit for CellData {
    fn shrink_to_fit(&mut self) {
        self.0.shrink_to_fit();
    }
}

impl TurboBincodeEncode for CellData {
    /// Groups persistable cells by [`ValueTypeId`] so each `type_id` — and the
    /// registry lookup that resolves it — is written only once per type rather
    /// than once per cell. The layout is:
    ///
    /// ```text
    /// [num-persistable-types]
    ///   per type: [type_id] [entry-count] [hole-count] [hole-index]* [encoded-value]*
    /// ```
    ///
    /// Within a type, cells are created with sequential indices `0, 1, 2, …`
    /// (see `find_cell_by_id`), so the index of each value is recovered from
    /// its *position* rather than stored. Cleared cells (see `update_cell`)
    /// leave holes in that range; those — expected to be rare — are listed
    /// explicitly as `hole-index`es. Values are emitted in ascending index
    /// order, skipping holes, so the decoder walks `0..entry-count + hole-count`
    /// and assigns each value the next non-hole slot. The common gap-free case
    /// costs a single `0` byte per group and nothing per cell.
    ///
    /// Entries whose value type is `Skip` or `HashOnly` (no bincode codec) form
    /// no group; they will be reconstructed on the next task execution after
    /// restore.
    fn encode(&self, encoder: &mut TurboBincodeEncoder) -> Result<(), EncodeError> {
        // Single pass over the map, bucketing entries by type. Inline-1
        // SmallVec avoids a heap allocation for the common one-cell-per-type
        // case. The `encode_fn` is a Copy fn pointer stashed on first insert so
        // the registry is consulted once per type, not once per entry.
        type Group<'a> = (AnyEncodeFn, SmallVec<[(u32, &'a SharedReference); 1]>);
        let mut groups: FxHashMap<ValueTypeId, Group<'_>> = FxHashMap::default();
        for (cell_id, reference) in self.0.iter() {
            let value_type = registry::get_value_type(cell_id.type_id);
            let ValueTypePersistence::Persistable(encode_fn, _) = value_type.persistence else {
                continue;
            };
            groups
                .entry(cell_id.type_id)
                .or_insert_with(|| (encode_fn, SmallVec::new()))
                .1
                .push((cell_id.index, reference));
        }
        groups.len().encode(encoder)?;
        for (type_id, (encode_fn, entries)) in &mut groups {
            // Sort by index so position encodes the index and the gaps between
            // consecutive indices are the holes.
            entries.sort_unstable_by_key(|(index, _)| *index);
            type_id.encode(encoder)?;
            entries.len().encode(encoder)?;
            // The holes are every index in `0..=max_index` not covered by an
            // entry: `max_index + 1 - entries.len()`. With indices sorted, the
            // holes preceding entry `i` are `[expected, entries[i].index)`.
            let hole_count = entries
                .last()
                .map_or(0u32, |(max_index, _)| max_index + 1 - entries.len() as u32);
            hole_count.encode(encoder)?;
            let mut expected = 0u32;
            for (index, _) in entries.iter() {
                while expected < *index {
                    expected.encode(encoder)?;
                    expected += 1;
                }
                expected += 1;
            }
            for (_, reference) in entries.iter() {
                encode_fn(&*reference.0, encoder)?;
            }
        }
        Ok(())
    }
}

impl<Context> TurboBincodeDecode<Context> for CellData {
    /// Mirrors [`CellData::encode`]: reads the type-grouped layout, resolving
    /// each `type_id`'s decode function once per group rather than once per
    /// cell.
    ///
    /// An unknown `type_id` is rejected by [`ValueTypeId::decode`]; a type
    /// whose value isn't `Persistable` is a decode error — the encoder forms no
    /// group for such types, so they should not appear on the wire.
    fn decode(decoder: &mut TurboBincodeDecoder) -> Result<Self, DecodeError> {
        let num_types = usize::decode(decoder)?;
        let mut map = InnerMap::default();
        // Reused across groups to recover each value's index by position.
        let mut holes: SmallVec<[u32; 4]> = SmallVec::new();
        for _ in 0..num_types {
            let type_id = ValueTypeId::decode(decoder)?;
            let value_type = registry::get_value_type(type_id);
            let ValueTypePersistence::Persistable(_, decode_fn) = value_type.persistence else {
                return Err(DecodeError::OtherString(format!(
                    "cell of type {} has no bincode decoder",
                    value_type.ty.global_name
                )));
            };
            let entry_count = usize::decode(decoder)?;
            let hole_count = u32::decode(decoder)?;
            holes.clear();
            holes.reserve(hole_count as usize);
            for _ in 0..hole_count {
                holes.push(u32::decode(decoder)?);
            }
            // Values were written in ascending index order with holes skipped;
            // walk the slots and assign each value the next non-hole index. The
            // hole list is itself ascending, so a single advancing cursor
            // suffices to test membership.
            let mut hole_cursor = 0usize;
            let mut slot = 0u32;
            for _ in 0..entry_count {
                while hole_cursor < holes.len() && holes[hole_cursor] == slot {
                    hole_cursor += 1;
                    slot += 1;
                }
                let reference = decode_fn(decoder)?;
                map.insert(
                    CellId {
                        type_id,
                        index: slot,
                    },
                    reference,
                );
                slot += 1;
            }
        }
        Ok(Self(map))
    }
}

impl_encode_for_turbo_bincode_encode!(CellData);
impl_decode_for_turbo_bincode_decode!(CellData);

#[cfg(test)]
mod tests {
    //! Two concerns are covered here:
    //!
    //! - `drop_partial` must partition cells by their `Evictability` — keep the non-evictable ones,
    //!   drop the rest. Tests cover every `(persistence, evictability)` combination the macro
    //!   currently emits, including the `Persistable + Never` combo (e.g. `DiskFileSystem`).
    //! - encode/decode must round-trip the type-grouped format, tolerating index gaps and dropping
    //!   non-persistable entries off the wire.
    use turbo_tasks::{self as turbo_tasks, VcValueType};

    use super::*;

    #[turbo_tasks::value]
    struct PersistableV(u32);

    #[turbo_tasks::value(evict = "never")]
    struct PersistableNeverV(u32);

    #[turbo_tasks::value(serialization = "skip")]
    struct SkipCheapV(
        #[turbo_tasks(trace_ignore)]
        #[allow(dead_code)]
        u32,
    );

    #[turbo_tasks::value(serialization = "skip", evict = "last")]
    struct SkipExpensiveV(
        #[turbo_tasks(trace_ignore)]
        #[allow(dead_code)]
        u32,
    );

    #[turbo_tasks::value(serialization = "skip", evict = "never", cell = "new", eq = "manual")]
    struct SessionStatefulV;

    #[turbo_tasks::value(serialization = "hash")]
    struct HashOnlyV(#[allow(dead_code)] u32);

    fn cell_of<V: VcValueType>(index: u32) -> CellId {
        CellId {
            type_id: V::get_value_type_id(),
            index,
        }
    }

    fn dummy_ref() -> SharedReference {
        // The drop_partial logic only inspects the key's type_id, not the
        // value, so any Any + Send + Sync works.
        SharedReference::new(triomphe::Arc::new(0u32))
    }

    #[test]
    fn drop_partial_partitions_by_evictability() {
        let mut data = CellData::new();
        data.insert(cell_of::<PersistableV>(0), dummy_ref());
        data.insert(cell_of::<PersistableNeverV>(0), dummy_ref());
        data.insert(cell_of::<SkipCheapV>(0), dummy_ref());
        data.insert(cell_of::<SkipExpensiveV>(0), dummy_ref());
        data.insert(cell_of::<SessionStatefulV>(0), dummy_ref());
        data.insert(cell_of::<HashOnlyV>(0), dummy_ref());

        assert_eq!(data.drop_partial(), DropPartialOutcome::HasResidue);
        assert_eq!(data.len(), 3);
        assert!(data.contains_key(&cell_of::<PersistableNeverV>(0)));
        assert!(data.contains_key(&cell_of::<SkipExpensiveV>(0)));
        assert!(data.contains_key(&cell_of::<SessionStatefulV>(0)));
        assert!(!data.contains_key(&cell_of::<PersistableV>(0)));
        assert!(!data.contains_key(&cell_of::<SkipCheapV>(0)));
        assert!(!data.contains_key(&cell_of::<HashOnlyV>(0)));
    }

    #[test]
    fn drop_partial_fully_empties_when_all_evictable() {
        let mut data = CellData::new();
        data.insert(cell_of::<PersistableV>(0), dummy_ref());
        data.insert(cell_of::<SkipCheapV>(0), dummy_ref());
        data.insert(cell_of::<HashOnlyV>(0), dummy_ref());

        assert_eq!(data.drop_partial(), DropPartialOutcome::Empty);
        assert!(data.is_empty());
    }

    #[test]
    fn drop_partial_keeps_everything_when_all_non_evictable() {
        let mut data = CellData::new();
        data.insert(cell_of::<PersistableNeverV>(0), dummy_ref());
        data.insert(cell_of::<SkipExpensiveV>(0), dummy_ref());
        data.insert(cell_of::<SessionStatefulV>(0), dummy_ref());

        assert_eq!(data.drop_partial(), DropPartialOutcome::HasResidue);
        assert_eq!(data.len(), 3);
    }

    #[test]
    fn drop_partial_on_empty_returns_empty() {
        let mut data = CellData::new();
        assert_eq!(data.drop_partial(), DropPartialOutcome::Empty);
    }

    // ---- encode/decode round-trip ----
    //
    // Round-trip tests must use type-correct values: encode/decode dispatch
    // through each value type's registered codec, which downcasts to the
    // concrete type. (`dummy_ref` above stores a bare `u32` — fine for
    // drop_partial, which only reads the key, but wrong here.)

    fn persistable_v(value: u32) -> SharedReference {
        SharedReference::new(triomphe::Arc::new(PersistableV(value)))
    }

    fn roundtrip(data: &CellData) -> CellData {
        let buf = turbo_bincode::turbo_bincode_encode(data).expect("encode");
        turbo_bincode::turbo_bincode_decode::<CellData>(&buf).expect("decode")
    }

    /// `SharedReference::eq` is pointer equality, so a decoded reference never
    /// equals the original. Compare the decoded `PersistableV` payloads instead.
    fn assert_persistable_eq(decoded: &CellData, expected: &[(CellId, u32)]) {
        assert_eq!(decoded.len(), expected.len(), "entry count");
        for (cell, value) in expected {
            let reference = decoded
                .get(cell)
                .unwrap_or_else(|| panic!("missing cell {cell:?}"));
            let actual = reference
                .0
                .downcast_ref::<PersistableV>()
                .expect("decoded value is a PersistableV");
            assert_eq!(actual.0, *value, "value for cell {cell:?}");
        }
    }

    #[test]
    fn roundtrip_empty() {
        let data = CellData::new();
        assert!(roundtrip(&data).is_empty());
    }

    #[test]
    fn roundtrip_single_cell() {
        let mut data = CellData::new();
        data.insert(cell_of::<PersistableV>(0), persistable_v(42));
        assert_persistable_eq(&roundtrip(&data), &[(cell_of::<PersistableV>(0), 42)]);
    }

    /// Build a `PersistableV` `CellData` from `(index, value)` pairs and
    /// round-trip it, asserting the decoded keys/values match exactly.
    fn check_roundtrip(pairs: &[(u32, u32)]) {
        let mut data = CellData::new();
        for (index, value) in pairs {
            data.insert(cell_of::<PersistableV>(*index), persistable_v(*value));
        }
        let expected: Vec<_> = pairs
            .iter()
            .map(|(index, value)| (cell_of::<PersistableV>(*index), *value))
            .collect();
        assert_persistable_eq(&roundtrip(&data), &expected);
    }

    #[test]
    fn roundtrip_preserves_index_gaps() {
        // A cleared cell leaves a hole; holes are encoded as the missing slots
        // and must survive the round-trip. Cover the interesting shapes:
        check_roundtrip(&[(0, 10), (2, 30)]); // single middle hole {0, _, 2}
        check_roundtrip(&[(1, 10), (2, 20)]); // leading hole {_, 1, 2}
        check_roundtrip(&[(0, 10), (3, 40)]); // consecutive holes {0, _, _, 3}
        check_roundtrip(&[(2, 20)]); // a lone high index {_, _, 2}
        check_roundtrip(&[(0, 1), (2, 3), (4, 5), (6, 7)]); // alternating holes
    }

    #[test]
    fn roundtrip_dense_range_costs_no_per_cell_index_bytes() {
        // The whole point of hole encoding: a gap-free group stores zero index
        // bytes. Encode a 100-cell dense group whose values are all empty
        // unit-ish payloads and confirm the size is dominated by the values,
        // with only a one-byte `0` hole-count for the group.
        let mut dense = CellData::new();
        let mut sparse_one = CellData::new();
        for i in 0..100u32 {
            dense.insert(cell_of::<PersistableV>(i), persistable_v(0));
        }
        // A single cell at index 99 has the same logical length but 99 holes.
        sparse_one.insert(cell_of::<PersistableV>(99), persistable_v(0));

        let dense_len = turbo_bincode::turbo_bincode_encode(&dense).unwrap().len();

        // `PersistableV(0)` encodes to a single varint byte, so a 100-cell
        // dense group is ~100 value bytes + a tiny header + one `0` hole byte.
        // If indices were stored per cell (the old format) it would be ~100
        // bytes larger; assert we're well under that to prove zero per-cell
        // index cost.
        assert!(
            dense_len <= 110,
            "dense 100-cell group spent per-cell index bytes: {dense_len} bytes"
        );

        // Both still round-trip correctly, including the all-holes-but-one case.
        assert_eq!(roundtrip(&dense).len(), 100);
        assert_persistable_eq(&roundtrip(&sparse_one), &[(cell_of::<PersistableV>(99), 0)]);
    }

    #[test]
    fn roundtrip_groups_multiple_types() {
        // Interleaved insertion across two persistable types exercises the
        // type grouping; every (CellId -> value) must survive.
        let mut data = CellData::new();
        data.insert(cell_of::<PersistableV>(0), persistable_v(1));
        data.insert(
            cell_of::<PersistableNeverV>(0),
            SharedReference::new(triomphe::Arc::new(PersistableNeverV(2))),
        );
        data.insert(cell_of::<PersistableV>(1), persistable_v(3));

        let decoded = roundtrip(&data);
        assert_eq!(decoded.len(), 3);
        assert_eq!(
            decoded
                .get(&cell_of::<PersistableV>(0))
                .unwrap()
                .0
                .downcast_ref::<PersistableV>()
                .unwrap()
                .0,
            1
        );
        assert_eq!(
            decoded
                .get(&cell_of::<PersistableV>(1))
                .unwrap()
                .0
                .downcast_ref::<PersistableV>()
                .unwrap()
                .0,
            3
        );
        assert_eq!(
            decoded
                .get(&cell_of::<PersistableNeverV>(0))
                .unwrap()
                .0
                .downcast_ref::<PersistableNeverV>()
                .unwrap()
                .0,
            2
        );
    }

    #[test]
    fn roundtrip_drops_non_persistable_entries() {
        // Skip / HashOnly cells have no codec and must not reach the wire;
        // persistable cells survive.
        let mut data = CellData::new();
        data.insert(cell_of::<PersistableV>(0), persistable_v(7));
        data.insert(cell_of::<SkipCheapV>(0), dummy_ref());
        data.insert(cell_of::<HashOnlyV>(0), dummy_ref());
        assert_persistable_eq(&roundtrip(&data), &[(cell_of::<PersistableV>(0), 7)]);
    }
}
