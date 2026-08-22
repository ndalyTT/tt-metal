# AutoDebug (revised): TTNN DeepSeek-V4-Flash functional decoder — HCA full-context failure

**Scope.** Source/artifact-only. No device command was run and no implementation or evidence file
was modified; only this file was overwritten. The `artifacts/` directory was live during this
investigation (new regression JSON kept appearing up to 02:27:53 UTC while I was reading), so every
artifact claim below is a snapshot as of **2026-08-22 02:29 UTC**.

**Correction to the previous `AUTODEBUG.md`.** Its headline — "the TTNN softmax invocation in
`_gathered_attention` … produces all-NaN" — is **refuted** by evidence that already exists in the
tree. `artifacts/hca_softmax_probe_width8321.json` isolates that exact softmax shape and shows the
default configuration is *finite* at PCC 0.9987269. Its hypothesis 2 (implicit last-tile padding
selects a defective branch) is also refuted: in the same probe,
`decoder_config_explicit_padding` and `decoder_config_stable` are numerically identical to every
digit. Its hypothesis 4 ("harness seed, mask, or cache-address error … low confidence") was the
right neighbourhood, and the reasoning that demoted it — "exact sampled writes passed at the
beginning, middle, and end of the reverse-mapped compressed cache … strongly demote page-table,
out-of-range-index, and ordinary gather bugs" — is the specific error: three spot samples of the
*stored* cache say nothing about the *gather that reads it*, and the gather itself was not probed
until 02:10.

---

## 1. Headline findings

### Finding 1 (root cause of the failure) — `ttnn.gather` silently switches to an unsound program factory when the index is wider than 1920

`FunctionalDecoder._cache_rows` (`tt/functional_decoder.py:1277-1289`) resolves logical rows to
physical paged rows with a page-table indirection:

```python
1281  physical_page = ttnn.gather(cache.page_table, dim=-1, index=page)
```

At layer 3 / position 1,048,575 the HCA branch called this once with `index` of width **8192**
against a `page_table` of width **256**, both ROW_MAJOR int32 in DRAM. (`cache.page_table` is created
ROW_MAJOR at `:428-432`. `page` must also be ROW_MAJOR, because `validate_on_program_cache_miss`
hard-fails on mismatched layouts — `gather_device_operation.cpp:88-93`, *"Input tensor and index
tensor must have the same layout"* — and the op runs without fatal. Nothing in
`pre_gather_transform_tensor` changes layout: `dim` is already last so no transpose, the rank-2→4D
step is a reshape, `fill_implicit_tile_padding` is skipped for RM, and the input slice to
`{1,1,1,256}` is a no-op — `gather.cpp:82-109`.)

`ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_device_operation.cpp:17-32`:

```cpp
constexpr uint32_t GATHER_WT_THRESHOLD = 60;
if (tensor_args.input_tensor.layout() == Layout::ROW_MAJOR) {
    const uint32_t W_index = input_index_tensor_shape[-1];
    constexpr uint32_t rm_w_threshold = GATHER_WT_THRESHOLD * tt::constants::TILE_WIDTH;   // 1920
    if (W_index > rm_w_threshold) { return RmSingleRowMultiCore{}; }
    return RmSingleRowSingleCore{};
}
```

The threshold keys on the **index** width, not the input width. 8192 > 1920 selects
`RmSingleRowMultiCore`; 1024 ≤ 1920 selects `RmSingleRowSingleCore`. **This is the only discrete
algorithm switch anywhere in `_cache_rows` between the failing and passing configurations.**

The two factories differ in exactly the way that matters:

| | single-core (passing) | multi-core (failing) |
|---|---|---|
| work split | over `H` rows; each core owns whole rows | over `W_index`; each core owns a **column slice** of the row |
| index read | `offset = 0`, full stick (`gather_reader_rm_single_row_single_core.cpp:57-63`) | `offset = w_start * elem_size` (`gather_reader_rm_single_row_multi_core.cpp:43,56-61`) |
| output write | `offset = 0`, full stick (`gather_writer_rm_single_row_single_core.cpp:66-71`) | `offset = w_start * elem_size` (`gather_writer_rm_single_row_multi_core.cpp:42,66-71`) |
| index CB page | full stick | `max_w_per_core * elem_size` (`gather_program_factory.cpp:555-566`) |

`w_start` is the running sum of per-core work from `split_work_to_cores`, so it is an arbitrary
integer — element granularity, not alignment granularity. Both tensors are DRAM interleaved, so
`noc_async_read_sharded` / `noc_async_write_sharded` take the `is_interleaved` arm
(`ttnn/cpp/ttnn/operations/data_movement/common/kernels/common.hpp:327-329, 377-378`) and pass the
raw byte offset straight to `get_noc_addr(page_id, offset_bytes, …)`. No alignment fix-up exists
anywhere on that path.

**On Blackhole that violates a hard hardware contract.**
`tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h:379-380`:

```
#define NOC_DRAM_READ_ALIGNMENT_BYTES 64
#define NOC_DRAM_WRITE_ALIGNMENT_BYTES 16
```

and a sibling op in the same repo states the consequence explicitly
(`ttnn/cpp/ttnn/operations/reduction/topk/device/topk_route_finish_program_factory.cpp:64-68`):

> "64 B slot size (not the elements' 2 B) because **Blackhole's NoC requires 64 B alignment on BOTH
> ends of a DRAM read** (`NOC_DRAM_READ_ALIGNMENT_BYTES`); the gatherer aligns each source face-row
> read down to a 64 B boundary within the 2048 B tile page and extracts the bf16 at (byte & 63)."

`ttnn::gather` itself already carries a narrow workaround for a related misread
(`gather.cpp:22-39`, `needs_rm_irregular_composite`: *"the composite arm then round-trips BOTH
tensors through TILE to dodge the `noc_async_*_sharded` misread"*) — but it fires only for
**RM block/width-sharded** operands, not for the RM **interleaved** case here.

The rule is machine-checked by the watcher, which makes this cheap to confirm on hardware
(`tt_metal/hw/inc/internal/debug/sanitize.h:532-534, 606-616`):

```cpp
alignment_mask = (dir == DEBUG_SANITIZE_NOC_READ ? NOC_DRAM_READ_ALIGNMENT_BYTES
                                                 : NOC_DRAM_WRITE_ALIGNMENT_BYTES) - 1;
...
if ((worker_addr & alignment_mask) != (noc_addr & alignment_mask)) {
    debug_sanitize_post_addr_and_hang(..., DebugSanitizeNocAlignment);
}
```

i.e. the L1 address and the DRAM address must be **congruent mod 64** for a DRAM read. The
multi-core reader's L1 destination is a circular-buffer pointer, aligned only to `L1_ALIGNMENT = 16`,
while its DRAM source carries `w_start * 4`; the two are congruent mod 64 only by coincidence.

*Why the existing watcher run did not catch this:* `artifacts/watcher_layer4.json` is a
**layer 4 (CSA), `seq_len=5`, `max_context=256`** gate. CSA never takes the HCA branch, and its
`_cache_rows` index widths are 8 / 128 / 512 — all below 1920. The clean 13,211-line watcher log is
therefore not counter-evidence; that path was never executed under the watcher.

**Quantitative fingerprint — this is the strongest single piece of evidence.**
`artifacts/autofix_hca_gather_probe.json` records, from a controlled pre-decode A/B on the same
device in the same process:

```
monolithic:          exact=false  finite=true  mismatched_row_count=1550
                     first_mismatched_rows=[96..103, 128..135]
chunked_then_concat: exact=true   finite=true  mismatched_row_count=0
```

The index array is the step function `page[j] = j // 32`. A read whose source address is rounded
*down* to a coarser alignment yields `page[j - δ]` instead of `page[j]`, which is wrong **only** for
the first `δ` positions of each 32-wide plateau. That predicts exactly what is observed: short runs
of wrong rows, each beginning at a multiple of 32, all values finite (they are still valid page
numbers, just the wrong ones).

Instantiating this with the board's real geometry — the Tracy profile of this same device records
`AVAILABLE WORKER CORE COUNT = 110` (`tracy/layer4_final/ops.csv`) — `split_work_to_cores(110, 8192)`
gives 52 cores × 75 and 58 cores × 74, so `w_start ∈ {0, 75, 150, …}`. Modelling a 64 B round-down on
the index read (`δ_r = w_start mod 16`) together with a 16 B round-down on the output write
(`δ_w = w_start mod 4`), the net shift for the second core is `11 − 3 = 8`, and it owns output
positions 72…146. Predicted first sixteen wrong rows:

```
[96, 97, 98, 99, 100, 101, 102, 103, 128, 129, 130, 131, 132, 133, 134, 135]
```

— **identical to the observed list**, and the modelled total is 1414 rows against 1550 observed
(9 % low; the shortfall is consistent with the unmodelled clobber/gap of 1–3 elements at each of the
~110 core boundaries, where consecutive cores' shifted write ranges overlap or leave a hole).

**Why the fix works, and why it is one step from the cliff.** `HCA_CACHE_GATHER_CHUNK_ROWS = 1024`
(`tt/functional_decoder.py:41`) keeps every `ttnn.gather` index at 1024 ≤ 1920, so every chunk takes
the single-core factory, which reads and writes whole sticks at `offset = 0` and is unconditionally
aligned. The safety margin is 1.875×, and **nothing in the code records that ceiling**. Raising the
constant to 2048 silently reintroduces the bug. A second reason to keep the constant a multiple of
16 (1024 already is): the chunk boundaries become DRAM byte offsets of `start × 4` for downstream
consumers, and only `start % 16 == 0` keeps those 64 B-aligned. `ttnn.slice` itself imposes no
alignment precondition on a DRAM-interleaved RM tensor (`slice.cpp:47-64` gates only on
`is_sharded`), so this is prudence, not a second live defect.

**The in-source comment is factually wrong** (`tt/functional_decoder.py:1388-1390`):

```python
# The single-core row-major embedding path corrupts wide
# 8,192-row x 512 gathers on Blackhole.  Keep every gather
# bounded, then compose the same logical bank on device.
```

It blames `ttnn.embedding`, and it blames the *single-core* path. Both are backwards: the culprit is
`ttnn.gather`'s **multi-core** row-major factory, and the single-core path is the one that works.
The comment as written would lead a future reader to "fix" this by chunking the embedding (useless
cost) while leaving the real invariant — chunk ≤ 1920 — undocumented.

### Finding 2 (independent, second defect) — `ttnn.softmax` without a compute-kernel config accumulates `sum(exp)` in a bfloat16 destination register across 261 tiles

This is a genuinely separate bug that only became visible once Finding 1 stopped producing NaNs.

`artifacts/hca_softmax_probe_width8321.json` isolates it with no cache, no gather and no model
state — a random `[1, 1, 64, 8321]` bf16 tensor against a torch fp32 softmax:

| variant | PCC | max abs err | row-sum min | row-sum max |
|---|---|---|---|---|
| `default_stable` (no compute config) | 0.9987269 | 2.31e-4 | **0.92004** | **1.09044** |
| `default_unstable_diagnostic` | 0.9992744 | 1.34e-4 | 0.93384 | 1.04049 |
| `decoder_config_stable` | 0.9999972 | 9.18e-6 | 0.99808 | 1.00108 |
| `decoder_config_explicit_padding` | 0.9999972 | 9.18e-6 | 0.99808 | 1.00108 |

A ±9 % error in the *row sum* is the decisive signature: the error is in the softmax **denominator**,
not in the elementwise `exp`.

Mechanism, from source. `ttnn.softmax`'s `compute_kernel_config` defaults to `nullopt`
(`softmax_nanobind.cpp:142-156`) and is filled in at
`softmax_device_operation.cpp:381-387`:

```cpp
const auto default_fidelity = (is_wormhole && is_fp32) ? MathFidelity::HiFi3 : MathFidelity::HiFi4;
return init_device_compute_kernel_config(arch, compute_kernel_config, default_fidelity,
                                         /*approx*/ true, /*fp32_dest_acc*/ is_fp32, /*l1_acc*/ false);
```

with `is_fp32 = (input.dtype() == FLOAT32)`. For a **bfloat16** input the default is therefore
`fp32_dest_acc_en = false`. Comparing OLD (default) to NEW (decoder config), the only knobs that
actually change are `fp32_dest_acc_en` (false→true) and `math_approx_mode` (true→false);
`math_fidelity` is already HiFi4 by default on Blackhole, and `packer_l1_acc` is destructured but
never referenced by any softmax factory (`softmax_program_factory_attention_optimized.cpp:70`).

With `fp32_dest_acc_en = false`, `im_cb_data_format = Float16_b`
(`softmax_program_factory_attention_optimized.cpp:85`) and the DEST register holds 16-bit data
(`docs/source/tt-metalium/tt_metal/advanced_topics/fp32_accuracy.rst:25`). The numeric-stable path
then runs `reduce<SUM, REDUCE_ROW>` as **261 sequential accumulations into one bf16 DEST tile**
(`ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.inl:531-560`; `Wt = ceil(8352/32) = 261`).
bf16 carries 8 significand bits, so `ulp(S)/S ∈ [0.39 %, 0.78 %]`, while each tile contributes
`S/261 ≈ 0.383 %` of the running total — i.e. every addend sits at roughly half an ulp of the
accumulator. `Wt = 261` is essentially exactly the 2⁸ = 256 stagnation point. The predicted
percent-level, per-row multiplicative error is precisely the observed 0.92–1.09 row-sum spread.

This is width-dependent, which is why the narrow layers were never affected: layer 0 reduces over
`Wt = 5` (128+1 keys) and layer 2/4 over `Wt = 21` (640+1), both far below the stagnation point.
(Caveat: the *current* layer-0/2/4 oracle artifacts were all regenerated post-fix, so they run
**with** the config. The previous `AUTODEBUG.md` quotes pre-fix numbers of 0.9999718 at 128 keys and
0.9999661 at 640 keys, which are consistent with this, but those artifacts have since been
overwritten and I cannot re-verify them.)
`math_approx_mode` also matters but contributes a *width-flat* few-ULP floor, so it cannot explain a
deficit that appears only at 8321. `tt-metal`'s own stress test documents the same failure mode:
`tests/ttnn/nightly/unit_tests/operations/fused/test_softmax_ulp.py:125-126` — *"wide-W +
`fp32_dest_acc_en=False` is the stress path on BH for normal logits; observed ~29 ULP"* — at
`Wt = 128`, against a threshold of 40. Extrapolating √n to `Wt = 261` exceeds their own threshold.
Corroborating design evidence: `ttnn.reduce` defaults `fp32_dest_acc_en = true` precisely because it
accumulates in DEST (`ttnn/cpp/ttnn/operations/reduction/generic/device/reduce_op.cpp:122-132`);
softmax, whose core is two reductions, does not.

One honest caveat on the mechanism: on this exact shape, turning `fp32_dest_acc_en` on also flips
the compute kernel from `compute/softmax.cpp` to `compute/softmax_large_tensor.cpp` via the L1
budget estimator (`softmax_program_factory_attention_optimized.cpp:136-155`), which additionally
caps accumulation depth at ≤80 tiles with fp32 cross-chunk partials. Both changes push the same
direction, so the conclusion holds, but "same kernel, wider accumulator" is not literally what
happens.

---

## 2. Evidence ledger — what is proved, what is inferred, what is neither

### 2a. Proved by persisted artifacts (device observations, reproducible from files in this tree)

| Claim | Artifact | Value |
|---|---|---|
| The full compressed cache seed is byte-exact and finite | `autofix_hca_seed_verify.json`, `autofix_hca_gather_probe.json`, `full_context_oracle_layer3.json` → `seeded_cache_ranges.compressed[0].full_range_verification` | `exact=true, finite=true, element_count=4194304` |
| One monolithic `_cache_rows` gather over the 8192×512 compressed cache is wrong | `autofix_hca_gather_probe.json` → `predecode_hca_cache_gather.monolithic` | `exact=false, finite=true, mismatched_row_count=1550, first_mismatched_rows=[96..103,128..135]` |
| The same rows gathered in 1024-row chunks and TT-concatenated are bit-exact | same file → `chunked_then_concat` | `exact=true, mismatched_row_count=0` |
| The default softmax at `[1,1,64,8321]` is finite but inaccurate | `hca_softmax_probe_width8321.json` | PCC 0.9987269, row sums 0.92004–1.09044 |
| The decoder compute config fixes that softmax | same file | PCC 0.999997206, row sums 0.99808–1.00108 |
| Explicit padding to width 8352 changes nothing | same file | `decoder_config_explicit_padding` ≡ `decoder_config_stable` to all digits |
| After both changes, layer 3 full-context passes | `full_context_oracle_layer3.json` (variant `current`) | `pcc=0.9999969767568819`, `bank_finite=true`, `decode_output.finite=true`, `traced_decode_deterministic=true` |
| Production `current` now behaves identically to the `decoder-config` diagnostic | `full_context_oracle_layer3.json` vs `autofix_hca_chunked_decoder_config.json` | Every field of `gathered_attention_oracle`, `decode_output`, `compressor_update` and `predecode_hca_cache_gather` is character-identical; only `command`, `gathered_softmax_variant` and `timestamp_utc` differ |
| Post-fix regression sweep is green | `full_context_oracle_layer{0,2,3,4}.json`, `long_context_oracle_layer4_seq6561.json`, `real_layer3_seq129.json`, `real_layer4_permuted_advancing_seq33.json` | all `status: passed`, PCC 0.99683–0.99999825 |
| The board has 110 worker cores | `tracy/layer4_final/ops.csv` | `AVAILABLE WORKER CORE COUNT = 110` |

### 2b. Reported in the problem statement but **not persisted anywhere in this tree**

* **"After the narrow chunked HCA gather, eager bank/logits/output are finite but attention PCC is
  only 0.9933646."** No artifact contains `0.9933646` (grepped). There is no
  `chunked gather + default softmax` JSON — the run appears to have been overwritten by
  `autofix_hca_chunked_decoder_config.json`. I treat the number as reliable but unverified here.
  It is independently corroborated in the right direction and magnitude by the persisted isolated
  probe: `(1 − 0.99336) / (1 − 0.99873) ≈ 5.2×`, exactly the amplification you expect when a per-row
  multiplicative denominator error is pushed through the PV matmul (attention output rows are
  near-parallel convex combinations of V, so a scale error is amplified by
  `E[out²]/var(out)` when it reaches PCC).

### 2c. Code-supported inference (not directly measured)

* The corrupting op inside `_cache_rows` is `ttnn.gather`, not `ttnn.embedding` and not the
  arithmetic. See §3.
* The specific hardware mechanism is an unaligned DRAM read/write offset on Blackhole. Supported by
  the alignment constants, the sibling op's comment, the existing `needs_rm_irregular_composite`
  workaround, and the exact first-16-row fingerprint reproduction; not directly instrumented.
* The 12 non-finite bank rows are a second-order consequence (a handful of physical-row indices
  landing out of range and reading uninitialised DRAM). See §4.

### 2d. Residual uncertainty — see §8.

---

## 3. Ranking the upstream source (seeding / page layout / compressor writes / cache construction / monolithic gather)

| Rank | Candidate | Verdict | Basis |
|---|---|---|---|
| **1** | **Monolithic `_cache_rows` gather** | **Proved defective** | Direct controlled A/B in one process on one device: identical logical work, `exact=false` (1550 rows) monolithic vs `exact=true` chunked (`autofix_hca_gather_probe.json`). This is the only candidate with a positive device proof. |
| — | Seeding | **Exonerated** | `_seed_pages` compares the *entire* physical compressed tensor against the permuted expectation (`tools/run_full_context_cache_oracle.py:126-148`): 4,194,304 elements, `exact=true`, `finite=true`. Not a sample — a full comparison. |
| — | Page layout / reverse permutation | **Exonerated** | The same full-range check is *permutation-aware* (`expected_pages[physical_pages] = logical_pages`, line 134), so it validates the page table's placement, not just the bytes. Plus three exact spot samples at logical rows 0 / 4096 / 8191 → physical 8160 / 4064 / 31, and a recorded table `sha256`. |
| — | Cache construction (`_page_tensor`, `ttnn.reshape` to `[8192,512]`) | **Exonerated** | Both the exact seed samples (`ttnn.reshape(cache.tensor, [rows,width])` then `ttnn.slice`) and the bit-exact chunked gather traverse the identical reshape and the identical buffer. If the construction or the reshape were wrong, the chunked gather could not be exact. |
| — | HCA compressor writes (`_update_compressor_decode`) | **Exonerated as this failure's source** | (i) The gather probe runs *before* any decode write and already shows 1550 wrong rows. (ii) The compressor writes exactly one row per step — entry `1048575 // 128 = 8191`, i.e. bank row 8319 — which is not among the 12 reported non-finite rows. (iii) `compressor_update.finite=true` in every failing artifact (min −1.890625, max 1.265625). Note this exonerates it *for this symptom*; the write itself is still not independently verified (see §7, gap G3). |
| — | `ttnn.embedding` | **Exonerated** | See §3a. |

### 3a. Why `ttnn.embedding` is not the culprit — the decisive contrast

`_gathered_attention` (`tt/functional_decoder.py:1035-1037`) performs an **8320-row** embedding over
an **8320 × 512** bf16 table — *larger* than the corrupt 8192-row case — with the same operand
profile: a ROW_MAJOR uint32 index (`decode_local_ordinals`, ROW_MAJOR at `:528`, concatenated with a
slice of `decode_attention_extra_indices`, which comes from `ttnn.arange`, whose default layout is
ROW_MAJOR at `ttnn/cpp/ttnn/operations/creation/creation.hpp:116,123`) against a TILE weight that
`embedding.cpp:29-32` untilizes internally. That gather is **correct**: the post-fix oracle reaches
PCC 0.9999969767568819 while the torch reference re-gathers from the same bank with the same
indices, which is impossible if the device gather were wrong. Prefill goes further still — a CSA
prefill chunk gathers `32 × 640 = 20,480` rows (`:1198`) and `long_prefill_layer4_seq6592.json`
passes.

`_gathered_attention` contains **no `ttnn.gather`**. That is the entire difference.

### 3b. Why the arithmetic in `_cache_rows` is also exonerated

Two independent arguments:

1. **The fingerprint constrains *which* value was corrupted.** `rows = physical_page*32 + (j mod 32)`
   is a sawtooth in `j`; a shift applied to `rows` (i.e. in `mul`/`add`/the final `typecast`/the
   embedding) would make essentially *every* output row wrong, not 18.9 % of them. Only a shift of a
   `page`-valued stream — the output of `ttnn.div` or of `ttnn.gather` — reproduces "wrong only for
   the first δ of every 32".
2. **Row-major eltwise on these tensors is width-invariant, on both the binary and the unary path.**
   *Binary* (`ttnn.div`-by-scalar lowers to `binary_ng` `DIV_FLOOR` via
   `binary_composite_op.cpp:170-183`; also `remainder`, `mul`, `add`): for a `[1, N]` ROW_MAJOR tensor
   the row-major path computes `cHt_r = 1`, `num_rows_per_tile = max(1, 1024/N_aligned) = 1`,
   `row_blocks_per_channel = div_up(1,1) = 1`, hence `rt_c_num_tiles = 1`
   (`binary_ng_program_factory.cpp:499-541`), and `split_work_to_cores(grid, 1)` yields **one core
   with one whole-stick page** — identically at N = 1024 and N = 8192.
   *Unary* (`ttnn.typecast`): the RM interleaved path chunks the stick at a fixed 4096-byte stride
   (64 B-aligned) with `out_num_tiles = 1` → also one core
   (`unary_program_factory.cpp:190-210`, RM branch at `unary_device_operation.cpp:189-199`), and is
   additionally proven correct **empirically at a width above the failing one**: `_gathered_attention`
   typecasts a ROW_MAJOR `[1, 8320]` int32→uint32 index every decode step.
   Between the two, every arithmetic op in `_cache_rows` is covered. There is simply no
   width-dependent behaviour in them to change.

So `ttnn.gather` is the only op in the chain that (a) can produce the observed fingerprint and
(b) changes program factory across the 1024↔8192 boundary.

---

## 4. Was the former `bank_finite=false` a real gathered-bank corruption, or a stale/aliased post-trace read?

**Both, in different artifacts — and this distinction is recorded in the tree.**

* **`autofix_hca_decoder_config.json` (02:01) — NOT valid evidence.** Its
  `gathered_attention_oracle` has no `capture_phase` and no `bank_nonfinite_row_count` keys, i.e. it
  predates the harness fix. That version read the TT handles stashed in `gathered_capture` — the
  *trace-capture-time* tensors — **after** trace replay, so it observed allocator-reused storage.
  The harness now says so itself (`tools/run_full_context_cache_oracle.py:399-402`): *"transient TT
  handles inspected after trace replay may point at allocator-reused storage and are not valid
  oracle evidence."* Its `bank_finite=false` and `actual_finite=false` should be discarded.

* **`autofix_hca_eager_current.json` (02:06) and `autofix_hca_seed_verify.json` (02:08) — REAL, at
  attention call time.** These carry
  `capture_phase: "first synchronized eager warmup inside gathered attention"` and
  `bank_nonfinite_row_count: 12`. This is a genuine in-call synchronous readback:
  * `capture_decode_trace` runs an unconditioned eager `decode_forward` at
    `tt/functional_decoder.py:1536`, then `synchronize_device` at `:1537`, and only then
    `begin_trace_capture` at `:1538`. The harness's `gather_call_count == 0` snapshot therefore
    lands in the eager pass.
  * `max_batch_size` defaults to 1, so `_batch_lanes` is empty and `decode_forward` makes exactly one
    `_gathered_attention` call; the harness never calls prefill.
  * `ttnn.to_torch` is a blocking, queue-ordered read (`ttnn/ttnn/operations/core.py:438-441` →
    `ttnn/cpp/ttnn/operations/core/core.hpp:33-34`, `blocking = true` by default →
    `enqueue_read_tensor` on the same in-order command queue).
  * The `bank` argument is `ttnn.reshape([1,8320,512] → [8320,512])` of the concat output, which
    takes the zero-copy view path (`reshape.cpp:613-624` → `PerformView`), aliasing the same
    address and holding a reference to the storage. There is no `ttnn.deallocate` anywhere in
    `functional_decoder.py`, so nothing frees it, and nothing writes between the matmul and the
    read.

**The remaining paradox, stated honestly.** In those same two artifacts `actual_finite` is **true**:
the eager attention output was finite even though the captured bank contained 12 non-finite rows,
all of them unmasked (at full context every one of the 8192 compressed entries is valid). Under IEEE
semantics that is impossible. Two explanations survive, and I cannot separate them without hardware:

1. **(favoured) Tenstorrent math does not guarantee IEEE NaN/Inf propagation.** The default softmax
   path compiles `EXP_APPROX = true` (`softmax_program_factory_attention_optimized.cpp:323`), which
   on Blackhole is the Schraudolph bit-trick exponential
   (`tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_exp.h:443-472`) — pure
   exponent-field arithmetic that returns a finite number for a non-finite input. The FPU's bf16
   matmul offers no IEEE guarantee either. So a NaN in the bank can become finite garbage rather
   than a NaN, which is exactly `actual_finite=true` alongside `decode_output.finite=false` (the
   traced replay, whose different DRAM residue produced larger garbage that overflowed downstream).
2. **(less likely) The host readback and the matmul saw different bytes.** Argued against by the
   view/blocking-read/no-writer chain above, but not formally excluded.

**Crucially, neither reading changes the conclusion.** The bank corruption is established
independently of the finiteness capture, by the pre-decode `exact`/`mismatched_row_count` probe.
Across the artifact sequence, the monolithic path is wrong, the chunked path is bit-exact, and
production chunking removes the 12 non-finite bank rows. The final PCC of 0.9999969767568819 also
includes the separate softmax compute-config fix; per the problem statement, chunking alone made
the eager bank/logits/output finite but left PCC at 0.9933646 (that intermediate is not persisted).

**Where the 12 non-finite rows come from (inference).** The shifted-index mechanism alone yields
*wrong but valid* page numbers, hence always-finite rows — which is precisely what the pre-decode
probe reports (`finite: true` with 1550 wrong rows). Non-finite values require some output positions
of the `ttnn.gather` to carry garbage rather than a shifted-but-valid page number — the natural
consequence of the misaligned *write* side, where consecutive cores' shifted destination ranges leave
1–3-element holes at ~1 in 4 of the ~110 core boundaries. A garbage `physical_page` makes
`rows = page*32 + r` exceed 8191, and the embedding then reads outside the cache buffer. DRAM is not
zeroed on allocation (`tt_metal/impl/buffers/buffer.cpp:514-539`; the only zeroing is the opt-in
`TT_METAL_CLEAR_DRAM`, default false, applied once at device init), so what those reads return depends
entirely on allocator history — finite leftovers in the fresh pre-decode probe, occasionally
non-finite mid-decode. That is inference, not proof; §7 experiment E3 settles it.

---

## 5. Verification: does the current source match the claimed fixes and the artifacts?

**Yes, on all four checks.**

1. **Chunked gather present.** `HCA_CACHE_GATHER_CHUNK_ROWS = 1024` at `tt/functional_decoder.py:41`,
   used at the single site `:1391-1400`. `ttnn.slice` end indices are exclusive
   (`slice_nanobind.cpp:56`), so the eight `[start, end)` chunks tile `[0, 8192)` with no gap or
   overlap; `min(...)` clamps a hypothetical remainder; `_cache_rows` returns rank-3 `[1, N, 512]`
   (`embedding.cpp:69-73`), and `ttnn.concat(..., dim=1)` of eight `[1,1024,512]` TILE bf16 tensors
   is exact — each part is exactly 32 tiles tall, so the tile-padded slow path
   (`concat.cpp:436-444`) is never entered. Confirmed on device by
   `chunked_then_concat.exact = true`.
2. **Softmax compute config present.** `tt/functional_decoder.py:1053-1058` passes
   `compute_kernel_config=self.compute_kernel_config` and `numeric_stable=True`;
   `self.compute_kernel_config` is HiFi4 / `math_approx_mode=False` / `fp32_dest_acc_en=True` /
   `packer_l1_acc=True` (`:202-208`). This is exactly what the harness's `decoder-config` diagnostic
   monkeypatches (`tools/run_full_context_cache_oracle.py:386-393`).
3. **Artifacts corroborate.** `full_context_oracle_layer3.json` was produced with
   `--gathered-softmax-variant current` (i.e. unmodified production) and its oracle block is
   character-identical to the `decoder-config` run, which is the exact signature of production
   already doing what the patch does. Both report `predecode_hca_cache_gather.production_strategy:
   "chunked_then_concat"` while the *monolithic* probe in the same run still fails — a live,
   in-tree regression guard for Finding 1.
4. **Trace safety unaffected.** The chunk loop bound is a build-time Python int
   (`decode_compressed_ordinals` is allocated in `_decode_constants`, `:534-539`), so the op graph is
   static and the trace is deterministic — `traced_decode_deterministic: true` over 3 replays. The
   ~+100 device ops (~12 % over the profiled 829-op decode window) are nowhere near the 256 MiB trace
   region.

**One discrepancy with the problem statement's narrative.** It presents the softmax config as part
of the sequence that produced the pass. The artifacts show it was **not** the fix for the NaNs:
`autofix_hca_decoder_config.json` ran with the decoder-config softmax and *still failed* with
`bank_finite=false`. Chunking alone removed the NaNs; the softmax config alone removed the residual
0.9934 accuracy gap. Two defects, two fixes, and the second one is not the cure for the first.

---

## 6. Prescribed experiments

### Regression guards (make the current green state hard to lose)

* **R1 — assert the gather threshold in code.** Add a static check next to
  `tt/functional_decoder.py:41` that `HCA_CACHE_GATHER_CHUNK_ROWS <= 1920` **and**
  `HCA_CACHE_GATHER_CHUNK_ROWS % 16 == 0`, with a comment citing
  `gather_device_operation.cpp:17-31` (`GATHER_WT_THRESHOLD * TILE_WIDTH`). Correct the wrong
  comment at `:1388-1390` at the same time.
* **R2 — keep the monolithic probe as a live canary.** `run_full_context_cache_oracle.py:335-364`
  already runs both strategies every time and asserts only on the chunked one. Keep it. Change the
  hard-coded `1024` at lines 339-340 to import `HCA_CACHE_GATHER_CHUNK_ROWS`, so the probe cannot
  drift from production.
* **R3 — upstream unit test for `RmSingleRowMultiCore`.** See gap G1 below; the minimal case is
  `ttnn.gather(input[1,256] RM int32, dim=-1, index[1,8192] RM uint32)` on Blackhole, asserting
  bit-exactness. Sweep index widths `{1920, 1921, 2048, 4096, 8192}` to pin the threshold.
* **R4 — upstream regression for wide default softmax.** `ttnn.softmax(x[1,1,64,8321] bf16, dim=-1,
  numeric_stable=True)` with **no** compute config, asserting `|row_sum − 1| < 1e-2`. Today nothing
  in `tests/ttnn/**/softmax*` combines bf16, W > 4096 and a default (absent) compute config under a
  tight gate.

### Distinguishing experiments (settle the residuals)

* **E0 — the cheapest decisive confirmation: run the failing case under the watcher.** Re-run
  `run_full_context_cache_oracle.py --layer 3` (which still executes the monolithic probe every time)
  with `TT_METAL_WATCHER=1` and a fresh `TT_METAL_LOGS_PATH`. If Finding 1's mechanism is right, the
  gather RM multi-core reader trips `DebugSanitizeNocAlignment`
  (`tt_metal/hw/inc/internal/debug/sanitize.h:606-616`) and hangs with the offending NOC and L1
  addresses in the log. Note the existing `watcher_layer4.json` cannot substitute — it is a CSA
  `seq_len=5` run that never reaches a >1920 index.
* **E0b — force the factory, change nothing else.** Raise `GATHER_WT_THRESHOLD`
  (`gather_device_operation.cpp:17`) above `8192/32 = 256` in a local build and re-run the probe. If
  the monolithic gather becomes bit-exact, the factory is conclusively identified with no model
  change at all.
* **E1 — isolate `ttnn.gather` from everything else.** Standalone script, no model: build
  `page_table[1,256]` RM int32 (reverse permutation) and `page[1,N]` RM uint32 with
  `page[j] = j // 32`; run `ttnn.gather` at `N ∈ {1024, 1920, 1921, 8192}` and compare against
  `torch.gather`. *Prediction:* exact at 1024 and 1920, wrong at 1921 and 8192, with wrong runs
  beginning at multiples of 32. This alone converts Finding 1 from "controlled A/B plus fingerprint"
  to "isolated op defect", and it is the single highest-value follow-up.
* **E2 — separate `gather` from `div`.** In the same script, dump `ttnn.to_torch(page)` before the
  gather at N = 8192 and compare to `torch.arange(8192) // 32`. *Prediction:* `page` is exact, and
  only the gather output is shifted. If `page` is already shifted, my §3b exoneration of the
  arithmetic is wrong and the ranking must move to `ttnn.div`.
* **E3 — settle the 12 non-finite rows.** At N = 8192, dump the gather output and count entries
  `≥ 256` (out of range for a 256-page table). *Prediction:* a small, non-zero count, whose positions
  cluster at core boundaries. That confirms the write-side hole mechanism and explains why the same
  op can report `finite=true` in one phase and produce NaNs in another.
* **E4 — settle the NaN-propagation paradox (§4).** Feed a bank containing a single deliberate NaN
  row through `_gathered_attention` twice: once with the default softmax, once with the decoder
  config. *Prediction, if explanation 1 holds:* default → finite garbage output; decoder config →
  NaN output. If both are NaN, explanation 2 (readback ≠ consumed bytes) moves up and the eager
  capture path needs re-auditing.
* **E5 — separate the two softmax knobs.** Two runs of `run_hca_softmax_probe.py` with
  (`fp32_dest_acc_en=True, math_approx_mode=True`) and
  (`fp32_dest_acc_en=False, math_approx_mode=False`). *Prediction:* the first passes (~0.9999),
  the second still fails (~0.9987). This proves `fp32_dest_acc_en` is the responsible knob rather
  than `math_approx_mode`.
* **E6 — persist the missing intermediate.** Re-run
  `run_full_context_cache_oracle.py --layer 3 --gathered-softmax-variant current` against a build
  with the chunked gather but the softmax config removed, and keep the artifact. This is the only
  missing cell in the 2×2 (chunked × softmax-config) matrix and the only source of the reported
  0.9933646.

---

## 7. Other potential issues (real, but not the cause of this failure)

* **G1 — `RmSingleRowMultiCore` has zero test coverage, and the tests that claim to cover it do not.**
  Every case in `tests/ttnn/unit_tests/operations/data_movement/test_gather.py` uses
  `layout=ttnn.Layout.TILE` — no ROW_MAJOR gather at all. The nightly file
  `tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py` does
  cover RM, and it has cases *labelled* multi-core:

  ```python
  # Multi-core RM (W > 60 * TILE_W = 1920).
  pytest.param((1, 1, 4, 2048), (1, 1, 4, 1024), -1, ..., id="RM_interleaved_multi_core"),
  ```

  but the factory selects on **`W_index`**, and `W_index = 1024 ≤ 1920`. Every such case — including
  the three sharded ones at lines 843-869, all with index width 1024 — therefore executes
  `RmSingleRowSingleCore`. **The multi-core row-major gather factory (added 2026-07-16 in
  `d424d9a594`) is not exercised by any test in the repository.** This is the most consequential
  secondary finding: it explains how a factory that misuses the NOC alignment contract on the
  repo's own primary architecture shipped and stayed shipped.
* **G2 — the full-context oracle is self-referential with respect to the bank.**
  `_attention_oracle` computes `expected` *from the captured TT `bank`*
  (`run_full_context_cache_oracle.py:171-185`), so a finite-but-wrong gathered bank inside the decode
  step would still yield a passing PCC. The only thing guarding the gather is
  `predecode_hca_cache_gather`, which runs outside the decode/trace context. That is adequate today
  (same code path, same shapes), but the gate does not actually verify the bank the traced decode
  consumes. Consider having the oracle rebuild the expected bank from the host page table and the
  seeded values, as `_seed_pages` already does.
* **G3 — the decode-time compressor write is never verified against an oracle.** The harness records
  only `compressor_update.{finite,min,max,mean,std}`; nothing checks that the pooled entry written to
  compressed entry `current_pos // ratio` equals a torch reference. This did not matter here (see
  §3), but it is an unguarded write into the same cache the gather reads.
* **G4 — `PagedTensor.row_lut` is dead code, and it is the safer design.** `_page_tensor` builds a
  full logical-row → physical-row LUT for every paged tensor (`tt/functional_decoder.py:431-436`,
  `config.py:456-461`, docstring: *"the row-address LUT consumed by device gathers"*), and **nothing
  reads `.row_lut`** anywhere in the model, tests or tools. Using it would reduce `_cache_rows` to
  two embeddings and delete the `div` / `gather` / `remainder` / `mul` / `add` chain entirely —
  including the `ttnn.gather` that caused this bug, and hence the need to chunk at all. It also
  costs unused DRAM: the local and compressor tables are 1,048,576 int32 = 4 MiB each, ~12–24 MiB per
  layer. Worth either wiring up or deleting. (Unverified on hardware; propose, do not assume.)
* **G5 — `ttnn.embedding` untilizes the entire weight table on every call.**
  `embedding.cpp:29-32` does `to_layout(weight, ROW_MAJOR)` unconditionally. Each
  `_cache_rows(self.cache.local, …)` therefore untilizes the full 1,048,576 × 512 bf16 = 1 GiB local
  cache per decode step, and chunking multiplies the compressed-cache untilize by 8× (8 × 8 MiB).
  Performance only, but it is most of why the layer-3 full-context decode is 32.5 ms.
* **G6 — chunking cost could be avoided.** Only the `ttnn.gather` needs to stay under 1920 wide.
  Hoisting just the page-table lookup into chunks — or precomputing it once, since
  `decode_compressed_ordinals` is a build-time constant and the page table is immutable — would keep
  the single 8192-row embedding (which is proven correct at 8320 and at 20,480 in prefill) and drop
  7 of the 8 redundant untilizes.
* **G7 — non-multiple chunk tails take a slower path.** At the audited config `8192 / 1024 = 8`
  exactly. For a `max_context` whose compressed entry count is not a multiple of 1024, the tail chunk
  may not be a multiple of 32, `embedding.cpp:46-58` then leaves `fused_tilized = false`, and the
  subsequent `ttnn.concat` falls back to `untilize_rm_retilize_concat` (`concat.cpp:436-444`). Still
  exact, just slower — worth a note, not a fix.

---

## 8. Residual uncertainty

1. **No device command was run.** Every device number here is read from persisted JSON; every
   mechanism is read from source. E1–E3 are the experiments that would convert Finding 1's mechanism
   from inference to measurement.
2. **The exact NOC misalignment semantics are hardware behaviour and are not derivable from source.**
   My round-down model reproduces the observed first sixteen mismatched rows exactly at the measured
   110-core grid, but predicts 1414 total wrong rows against 1550 observed. I attribute the 9 % gap
   to write-side clobber/gap at core boundaries, which I did not model. Treat the mechanism as
   strongly indicated, and the arithmetic as corroboration rather than proof.
3. **`ttnn.div` is exonerated by argument, not by measurement** (§3b). E2 settles it.
4. **The `actual_finite=true` / `bank_finite=false` paradox (§4) is unresolved between two
   explanations.** E4 settles it. It does not affect the root-cause conclusion.
5. **The 0.9933646 datum has no artifact.** E6 restores it.
6. **The 12 non-finite bank rows cannot be matched against the 1550-row mismatch set**, because only
   `first_mismatched_rows[:16]` is persisted (`run_full_context_cache_oracle.py:356`) and the probe
   gather is a different invocation from the in-decode one. Membership is plausible — the seven
   contiguous clusters at compressed rows {147,148}, {1724}, {2623}, {3447-3449}, {4195},
   {5822,5823}, {7450,7451} spread roughly one per 1024-row region — but unverified.
7. **I could not diff the source as it stood during the failing runs.** `models/autoports/` is
   untracked in git, so "the 02:06/02:08 runs used the monolithic gather" rests on file mtimes
   (`tt/functional_decoder.py` modified 02:15:29, after those runs), the harness's own assertion text
   changing from "monolithic" to "chunked", and the A/B result — not on a diff.
8. **The artifact directory was being written during this investigation.** Files
   `full_context_oracle_layer0/2/4.json`, `real_layer3_seq129.json` and
   `real_layer4_permuted_advancing_seq33.json` all changed between my first and last read. Re-check
   timestamps before quoting any number here.
