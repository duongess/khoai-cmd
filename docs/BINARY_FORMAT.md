# Binary formats

All multibyte integers and floating point values are little endian. Record sizes
below are packed, with no padding. The numeric magic constants are authoritative:
the KHOA constant `0x4B484F41` occupies bytes `41 4F 48 4B`, and the KVOC
constant `0x4B564F43` occupies bytes `43 4F 56 4B`. KGRP `0x5052474B` occupies
bytes `4B 47 52 50`. Readers compare the numeric values after little-endian decoding.

## Model file: KHOA v1

The model starts with a 64-byte `ModelHeader`:

| Offset | Size | Field | Format |
| ---: | ---: | --- | --- |
| 0 | 4 | `magic` | `0x4B484F41` (KHOA constant) |
| 4 | 4 | `version` | `1` |
| 8 | 4 | `vocab_size` | unsigned 32-bit |
| 12 | 4 | `d_model` | unsigned 32-bit |
| 16 | 4 | `n_layers` | unsigned 32-bit |
| 20 | 4 | `n_heads` | unsigned 32-bit |
| 24 | 4 | `n_kv_heads` | unsigned 32-bit |
| 28 | 4 | `d_ff` | unsigned 32-bit |
| 32 | 4 | `max_seq_len` | unsigned 32-bit |
| 36 | 4 | `quant_type` | `1` for Q4_0 |
| 40 | 24 | `reserved` | zero bytes from the current exporter |

After the header come float32 vectors: all layer attention norms, all layer
feed-forward norms, then the final norm. Next come Q4_0 matrices: token
embeddings, then all layers of each matrix family in this order: `wq`, `wk`,
`wv`, `wo`, `w_gate`, `w_up`, `w_down`. The embedding matrix is also the output
projection. The model vocabulary size must equal the KVOC count.

Each 18-byte `BlockQ4_0` represents 32 values:

| Offset | Size | Field | Format |
| ---: | ---: | --- | --- |
| 0 | 2 | `scale_fp16` | IEEE 754 binary16 |
| 2 | 16 | `qs` | two 4-bit values per byte |

For byte `qs[j]`, the even value is `(qs[j] & 15) - 8` and the odd value is
`(qs[j] >> 4) - 8`; multiply both by the block scale. Q4 matrix column counts
must be divisible by 32.

## Vocabulary file: KVOC

| Offset | Size | Field | Format |
| ---: | ---: | --- | --- |
| 0 | 4 | `magic` | `0x4B564F43` (KVOC constant) |
| 4 | 4 | `count` | unsigned 32-bit, 1 through 200000 for the C++ reader |
| 8 | variable | token entries | consecutive token IDs from zero |

Each token entry contains a 4-byte float32 BPE merge score, a 2-byte unsigned
UTF-8 byte length, then exactly that many token bytes. The special IDs
are `pad=0`, `bos=1`, `eos=2`, `unk=3`, `context=4`, `query=5`, `response=6`,
and `template=7`.
The tokenizer uses U+2581 Metaspace markers for spaces.

## Graph file: KGRP v1, v2, and v3

The graph starts with a 56-byte `GraphHeader`:

| Offset | Size | Field | Format |
| ---: | ---: | --- | --- |
| 0 | 4 | `magic` | `0x5052474B` (KGRP) |
| 4 | 4 | `version` | `1`, `2`, or `3` |
| 8 | 4 | `node_count` | unsigned 32-bit |
| 12 | 4 | `edge_count` | unsigned 32-bit |
| 16 | 8 | `nodes_offset` | byte offset from file start |
| 24 | 8 | `csr_offset` | byte offset from file start |
| 32 | 8 | `edges_offset` | byte offset from file start |
| 40 | 8 | `strings_offset` | byte offset from file start |
| 48 | 8 | `strings_size` | string table size in bytes |

Each 16-byte `GraphNode` has four unsigned 32-bit string-table offsets:
`id` at offset 0, `label` at 4, `content` at 8, and `type` at 12.

The CSR array has `node_count + 1` little-endian unsigned 64-bit entries.
`csr[i]` and `csr[i+1]` delimit node `i`'s outgoing edge records by **edge
index**, not byte offset; the first entry is zero and the final entry equals
`edge_count`. Edges are directed and the compiler sorts each source's outgoing
edges by descending weight.

Each 12-byte `GraphEdge` has a 4-byte unsigned target **node index** at offset
0, a 4-byte unsigned edge-type string offset at 4, and a 4-byte float32 weight
at 8. Weights must be finite and nonnegative. The string table contains
NUL-terminated UTF-8 strings; all node and edge strings must be nonempty.

KGRP v2 keeps the 56-byte header, CSR, and edge layout. Its 24-byte node adds
unsigned 32-bit offsets for JSON alias and tag arrays at bytes 16 and 20.

KGRP v3 also keeps the 56-byte header, CSR, and edge layout. Its 44-byte node
contains eleven unsigned 32-bit string offsets in this order:

| Offset | Field |
| ---: | --- |
| 0, 4, 8, 12 | `id`, `label`, `content`, `type` |
| 16, 20 | JSON `aliases`, JSON `tags` |
| 24, 28 | `tool`, `summary` |
| 32, 36 | `template`, JSON `slots` |
| 40 | embedded index seed texts |

The first v3 string-table entry, at relative offset zero, is the compiled
synonym lexicon: `canonical<TAB>variant|variant...` lines, or `-` when no lexicon
is supplied. The seed field uses ASCII record separator (byte `1E`) between
single-line UTF-8 seed texts. A single unit separator (byte `1F`) marks an
empty seed list. The compiler rejects these control bytes in source seed text.
Every node string offset refers to a NUL-terminated entry in the same table.
The runtime reads all three KGRP versions; v3 is the compiler's current output.
