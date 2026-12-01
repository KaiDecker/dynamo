// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A prompt's token ids written as a packed protobuf field in one pass.
//!
//! prost writes a packed repeated integer field one varint byte at a time: each byte is a
//! separate append to the output buffer, after it has sized the field once per enclosing message.
//! With a 50k-token prompt that is most of the CPU a sidecar spends sending a request.
//! `put_packed_ids` writes the same bytes after sizing the ids once.

use bytes::BufMut;

/// A token id as a generated message holds it.
pub trait PackedId: Copy {
    /// The value protobuf writes as a varint.
    fn varint(self) -> u64;
}

impl PackedId for u32 {
    #[inline]
    fn varint(self) -> u64 {
        u64::from(self)
    }
}

/// `int64`: protobuf writes a negative value as its 64-bit two's complement, in ten bytes.
impl PackedId for i64 {
    #[inline]
    fn varint(self) -> u64 {
        self as u64
    }
}

/// The one-byte key of length-delimited field `number` (1 to 15), for a `put_packed_ids` path.
pub const fn key(number: u8) -> u8 {
    assert!(number >= 1 && number <= 15);
    (number << 3) | 2
}

/// Most message fields a `put_packed_ids` path may put around the packed field.
const MAX_MESSAGES: usize = 4;

/// Write `ids` as a packed varint field nested in message fields.
///
/// `path` holds the keys (see [`key`]) of the fields from the outermost message field to the
/// packed field itself. The bytes are what prost writes for the same fields: the enclosing
/// messages are always present, and an empty `ids` leaves the packed field out.
pub fn put_packed_ids<T: PackedId>(path: &[u8], ids: &[T], dst: &mut impl BufMut) {
    let (&ids_key, messages) = path.split_last().expect("a path names the packed field");
    assert!(messages.len() <= MAX_MESSAGES);
    let packed: usize = ids.iter().map(|&id| varint_len(id.varint())).sum();

    // Lengths of the message fields' contents, innermost first.
    let mut lengths = [0usize; MAX_MESSAGES];
    let mut inner = if ids.is_empty() {
        0
    } else {
        1 + varint_len(packed as u64) + packed
    };
    for length in lengths.iter_mut().take(messages.len()) {
        *length = inner;
        inner = 1 + varint_len(inner as u64) + inner;
    }
    for (&message_key, &length) in messages.iter().zip(lengths[..messages.len()].iter().rev()) {
        dst.put_u8(message_key);
        put_varint(length as u64, dst);
    }
    if ids.is_empty() {
        return;
    }
    dst.put_u8(ids_key);
    put_varint(packed as u64, dst);
    let mut bytes = vec![0u8; packed + PACK_SLACK];
    let written = pack_varints(ids, &mut bytes);
    debug_assert_eq!(written, packed);
    dst.put_slice(&bytes[..packed]);
}

/// Bytes of `value` as a varint: one per started 7 bits.
#[inline]
fn varint_len(value: u64) -> usize {
    ((value | 1).ilog2() as usize * 9 + 73) / 64
}

fn put_varint(mut value: u64, dst: &mut impl BufMut) {
    while value >= 0x80 {
        dst.put_u8(value as u8 | 0x80);
        value >>= 7;
    }
    dst.put_u8(value as u8);
}

/// Bytes past the packed length that `pack_varints` may write: it stores each id below 2^28 as a
/// whole 4-byte word, of which a one-byte varint keeps only the first.
const PACK_SLACK: usize = 3;

/// The continuation bits of a varint of `len` bytes, as the low bytes of a little-endian word.
const CONTINUATION: [u32; 5] = [0, 0, 0x80, 0x8080, 0x80_8080];

/// Write `ids` as varints into `out`, which must hold their packed length plus `PACK_SLACK`.
/// Returns the packed length.
fn pack_varints<T: PackedId>(ids: &[T], out: &mut [u8]) -> usize {
    let mut at = 0;
    for &id in ids {
        let mut value = id.varint();
        if value < 1 << 28 {
            // Token ids land here. Spread the four 7-bit groups over four bytes, then set the
            // continuation bits. Bytes past the varint's length are zero and the next id
            // overwrites them.
            let id = value as u32;
            let len = 1
                + usize::from(id >= 1 << 7)
                + usize::from(id >= 1 << 14)
                + usize::from(id >= 1 << 21);
            let word = (id & 0x7f)
                | ((id << 1) & 0x7f00)
                | ((id << 2) & 0x7f_0000)
                | ((id << 3) & 0x7f00_0000)
                | CONTINUATION[len];
            out[at..at + 4].copy_from_slice(&word.to_le_bytes());
            at += len;
        } else {
            while value >= 0x80 {
                out[at] = value as u8 | 0x80;
                value >>= 7;
                at += 1;
            }
            out[at] = value as u8;
            at += 1;
        }
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values on both sides of every varint length boundary, then a long run of mixed lengths.
    fn sample() -> Vec<u64> {
        let mut values = vec![0, 1, u64::from(u32::MAX), u64::MAX];
        for bits in (7..64).step_by(7) {
            values.extend([(1 << bits) - 1, 1 << bits]);
        }
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..50_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // Shift by a varying amount so every varint length occurs.
            values.push(state >> (state % 64));
        }
        values
    }

    fn put<T: PackedId>(path: &[u8], ids: &[T]) -> Vec<u8> {
        let mut bytes = Vec::new();
        put_packed_ids(path, ids, &mut bytes);
        bytes
    }

    #[test]
    fn a_packed_field_is_what_prost_writes() {
        let unsigned: Vec<u32> = sample().iter().map(|&value| value as u32).collect();
        let mut expected = Vec::new();
        prost::encoding::uint32::encode_packed(1, &unsigned, &mut expected);
        assert_eq!(put(&[key(1)], &unsigned), expected);

        // Half of these are negative: ten bytes each.
        let signed: Vec<i64> = sample().iter().map(|&value| value as i64).collect();
        let mut expected = Vec::new();
        prost::encoding::int64::encode_packed(1, &signed, &mut expected);
        assert_eq!(put(&[key(1)], &signed), expected);
    }

    #[test]
    fn enclosing_messages_carry_the_lengths_prost_writes() {
        // `outer { middle = 3 { inner = 1 { ids = 1 } } }`, built with prost's own field writers.
        for ids in [vec![], vec![0u32], vec![300; 200], vec![u32::MAX; 20_000]] {
            let mut packed = Vec::new();
            prost::encoding::uint32::encode_packed(1, &ids, &mut packed);
            let mut inner = Vec::new();
            prost::encoding::bytes::encode(1, &packed, &mut inner);
            let mut expected = Vec::new();
            prost::encoding::bytes::encode(3, &inner, &mut expected);
            assert_eq!(
                put(&[key(3), key(1), key(1)], &ids),
                expected,
                "{} ids",
                ids.len()
            );
        }
    }
}
