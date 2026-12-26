// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Compact per-superblock `deep_bands` exact `FP32` exception entries for
//! `FormatId::Fp32SevenOctaveSplitDraft = 12`.
//!
//! Each escaped element stores `2 x u32`:
//! - `word 0`: `(row_local & 0xF) | ((col_in_group & 0x7FF) << 4)`
//! - `word 1`: `raw_fp32_u32` (bit-exact IEEE-754 `FP32` pattern)
//!
//! Used by: `encoder.rs`, `decoder.rs`.

/// Single escaped finite `FP32` element inside a `[16 x (group_k_blocks * 64)]` super-block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepBandEntryFp32 {
    pub row_local: u8,
    pub col_in_group: u16,
    pub raw_fp32_u32: u32,
}

impl DeepBandEntryFp32 {
    #[inline]
    pub const fn pack_coord_word(&self) -> u32 {
        ((self.row_local as u32) & 0xF) | (((self.col_in_group as u32) & 0x7FF) << 4)
    }

    #[inline]
    pub const fn unpack_coord_word(word: u32) -> (usize, usize) {
        let row_local = (word & 0xF) as usize;
        let col_in_group = ((word >> 4) & 0x7FF) as usize;
        (row_local, col_in_group)
    }
}

/// Serialize per-superblock `deep_bands` directory and entries into `buf2_words`.
/// Returns `(dir_word_off, entries_word_off)`.
pub fn append_deep_bands_fp32(
    buf2_words: &mut Vec<u32>,
    superblock_entries: &[Vec<DeepBandEntryFp32>],
) -> (u32, u32) {
    let dir_word_off = buf2_words.len() as u32;
    let num_sb = superblock_entries.len();
    buf2_words.reserve(num_sb + 1);
    let mut running_word_off = 0u32;
    for entries in superblock_entries {
        buf2_words.push(running_word_off);
        running_word_off = running_word_off.saturating_add((entries.len() * 2) as u32);
    }
    buf2_words.push(running_word_off);

    let entries_word_off = buf2_words.len() as u32;
    buf2_words.reserve(running_word_off as usize);
    for entries in superblock_entries {
        for e in entries {
            buf2_words.push(e.pack_coord_word());
            buf2_words.push(e.raw_fp32_u32);
        }
    }
    (dir_word_off, entries_word_off)
}
