/// Remembers values that take a while to compute. A new one replaces the one before it in the
/// slot that its key hashes to, so there are never more than `SLOTS`.
pub(crate) struct Cache<T, const KEY: usize, const SLOTS: usize> {
    slots: Box<[Option<(Key<KEY>, T)>]>,
}

/// The bits of all numbers that a value depends on.
pub(crate) type Key<const KEY: usize> = [u32; KEY];

impl<T, const KEY: usize, const SLOTS: usize> Default for Cache<T, KEY, SLOTS> {
    fn default() -> Self {
        Self {
            slots: std::iter::repeat_with(|| None).take(SLOTS).collect(),
        }
    }
}

impl<T, const KEY: usize, const SLOTS: usize> Cache<T, KEY, SLOTS> {
    pub(crate) fn get(&mut self, key: Key<KEY>, compute: impl FnOnce() -> T) -> &T {
        let slot = self.get_slot(key, compute);
        self.slot(slot)
    }

    pub(crate) fn get_slot(&mut self, key: Key<KEY>, compute: impl FnOnce() -> T) -> usize {
        let hash = key.iter().fold(0, |hash: u32, bits| {
            (hash.rotate_left(5) ^ bits).wrapping_mul(0x9e37_79b9)
        });
        let sets = (SLOTS / 2).max(1);
        let base = ((hash >> 16) as usize % sets) * 2;
        let holds = |slot: &Option<(Key<KEY>, T)>| {
            slot.as_ref().is_some_and(|(slot_key, _)| *slot_key == key)
        };
        if !holds(&self.slots[base]) {
            // Either the value is in the second slot, or the older one of the two makes room.
            if base + 1 < SLOTS {
                self.slots.swap(base, base + 1);
            }
            self.slots[base].take_if(|(slot_key, _)| *slot_key != key);
        }
        self.slots[base].get_or_insert_with(|| (key, compute()));
        base
    }

    #[inline(always)]
    pub(crate) fn slot(&self, index: usize) -> &T {
        &self.slots[index].as_ref().expect("cache slot populated").1
    }
}
