# AutoDebug: official-kernel differential gap

Date: 2026-08-23 UTC

## Headline findings

1. **The missing official CUDA/TileLang differential cannot be produced on
   this host. This is an external NVIDIA-runtime limitation, not a presently
   identified model-code bug.** The project interpreter reports PyTorch
   `2.11.0+cpu`, `torch.version.cuda = None`,
   `torch.cuda.is_available() = false`, and zero CUDA devices. There is no
   `/dev/nvidia*`, `nvidia-smi`, `nvcc`, `libcuda`, loaded NVIDIA kernel module,
   installed `tilelang`, or installed `fast_hadamard_transform`. PCI inspection
   exposes only AMD display hardware. Importing the checkpoint's official
   `inference/kernel.py` fails immediately with
   `ModuleNotFoundError: No module named 'tilelang'`. The official launch path
   also explicitly selects CUDA in `inference/generate.py:75-92`, while
   `inference/requirements.txt` requires `tilelang==0.1.8` and the CUDA-backed
   `fast_hadamard_transform` package. Installing Python packages cannot create
   the absent NVIDIA device/driver.

2. **No remaining clear-cut mathematical translation bug was found in the
   seven CPU replacements after the RNE and BF16-probability repairs.** Cheap
   independent host oracles produced exact matches for the two quantizers and
   Hadamard ordering: FP8 activation quantization had 0 quantized-byte and 0
   scale mismatches over 257 x 128 random BF16 inputs; FP4 activation
   quantization had 0 packed-byte and 0 scale mismatches against PyTorch's OCP
   E2M1 test converter over 257 x 128 inputs; and the iterative Hadamard had 0
   BF16-bit mismatches against the independent recursive Sylvester
   implementation over 2,176 values. Static inspection also confirms low-nibble
   then high-nibble packing, including signed-zero code 8, agrees with
   PyTorch's `pack_uint4` convention. These observations refute the previously
   fixed midpoint, signed-zero, packing-order, sparse BF16-boundary, and
   Hadamard-order hypotheses. They do **not** substitute for CUDA execution.

3. **The runner is algebraically equivalent but not numerically identical to
   the official kernels by construction in three places. The acceptance gap is
   therefore real, even though these are not proven semantic bugs.** The CPU
   GEMMs dequantize the whole reduction and call one `torch.mm`
   (`run_hf_reference_cpu.py:118-178`); TileLang accumulates separately scaled
   K blocks (`inference/kernel.py:203-254,441-515`). The CPU sparse attention
   evaluates one global softmax (`run_hf_reference_cpu.py:181-206`); TileLang
   performs an online 64-entry-block reduction and rescales its numerator and
   denominator each block (`inference/kernel.py:276-352`). CPU Sinkhorn uses
   `torch.softmax` (`run_hf_reference_cpu.py:223-228`), whereas TileLang spells
   out max, exponential, and reduction (`inference/kernel.py:397-423`). A
   source-literal *host emulation* showed:

   - FP8 GEMM: 1/1,792 BF16 outputs differed, maximum absolute delta
     `0.0001220703125`;
   - FP4 GEMM: 0/1,792 differed in that seed (other shapes/reduction orders are
     still unproved);
   - 640-key sparse attention: 779/2,048 BF16 outputs differed, maximum absolute
     delta `0.001953125`;
   - Sinkhorn combination matrix: 209 values differed from explicit host
     max/exp/sum evaluation, maximum absolute delta `1.1920928955078125e-07`;
   - Hadamard: 0/2,176 BF16-bit mismatches against recursive Sylvester order.

   These deltas are predicted by different reduction/evaluation orders and do
   not establish that the CPU result is outside an acceptable official
   tolerance. Conversely, mathematical equivalence and small host deltas do
   not establish the tolerance. Only a retained official-kernel differential
   can adjudicate this. Until then, the 100-token artifact is accurately a
   **checkpoint model with CPU kernel translations**, not a proven
   bit-identical or tolerance-qualified official CUDA numerical control.

## Direct observations versus interpretations

### Direct observations

- The official kernel source is entirely decorated with `@tilelang.jit` and
  imports TileLang at module import time (`inference/kernel.py:1-3,40,128,203,
  276,371,441`). It has no CPU backend or golden-output mode.
- The checkpoint contains no custom-kernel golden vectors or kernel differential
  tests. The local `DeepSeek-V4-Flash-0731-REAP` kernel/model files are byte-for-
  byte copies of the same source (kernel SHA256
  `59b325083d7103975cba025bd0d60ea343bb82d8fff53088afb7c04bd380c0c2`),
  so they are not an independent oracle.
- The official model uses `scale_fmt="ue8m0"`, FP8 E8M0 scales, FP4 expert
  weights, 64/128 activation-QAT block sizes, FP4 QAT block size 32, sparse
  attention, HC Sinkhorn, and 128-wide Hadamard rotation. Thus all seven
  replacements are live in the complete 43-layer reference.
- `act_quant` matches an independent formula based on PyTorch's native E4M3FN
  conversion and power-of-two scale encoding in the sampled production mode.
- `fp4_act_quant` matches PyTorch's installed OCP E2M1 converter byte-for-byte
  on the sampled input. PyTorch's converter also establishes the pack order:
  element 0 is the low nibble and element 1 the high nibble.
- The repaired `sparse_attn` does cast exponentials to BF16 before its value
  contraction (`run_hf_reference_cpu.py:202-205`), matching the official
  `acc_s_cast` boundary (`inference/kernel.py:340-343`).
- The external `fast_hadamard_transform` project documents the operation as
  multiplication by the conventional Hadamard matrix; the independent local
  recursive implementation agrees bit-for-bit with the runner for width 128.
  The checkpoint requirement does not pin a package version, so a future
  official differential must record its exact package version or commit.

### Interpretations

- The quantizer and Hadamard host results strongly support their logical
  translation. They cannot prove TileLang cast, reduction, or CUDA intrinsic
  behavior.
- The GEMM, sparse, and Sinkhorn host deltas are expected consequences of
  mathematically equivalent evaluation orders. Calling any one of them a
  correctness defect without a stated official tolerance would overclaim.
- The comparatively broad sparse mismatch count makes sparse attention the
  highest-priority official differential, but its maximum delta is one small
  BF16 quantum in this probe. It is an isolated numerical-risk hypothesis, not
  a demonstrated wrong-output root cause.
- The current complete 100-token CPU artifact can remain useful as a frozen
  CPU-translated reference. It does not close `STAGE_REVIEW_REREVIEW3.md`'s
  explicit all-kernel official-path differential requirement.

## Kernel-by-kernel adjudication

| Translation | Static/host evidence | Finding | What remains |
| --- | --- | --- | --- |
| `act_quant` | 0 byte/scale mismatches against independent E4M3FN/power-of-two formula; production uses rounded E8M0 mode | Known formula appears correct | CUDA TileLang cast/reduction differential, including inplace and block sizes 64/128 |
| `fp4_act_quant` | 0 packed-byte/scale mismatches against PyTorch OCP E2M1; midpoint and signed-zero cases covered | Prior bug is fixed; packing order is refuted as a suspect | Official TileLang FP4 cast for inplace/non-inplace |
| `fp8_gemm` | Algebra and scale indexing match; source-block host emulation differed in 1/1,792 BF16 values, max `1.22e-4` | No semantic indexing bug found; reduction-order risk remains | Official CUDA outputs and an evidence-backed tolerance over checkpoint-like shapes |
| `fp4_gemm` | Low/high unpack and per-32/per-128 scales match; sampled blockwise host emulation was exact | No semantic packing/scale bug found | CUDA FP4-to-FP8 cast and GEMM accumulation across more shapes |
| `sparse_attn` | Gather/mask/sink algebra and BF16 probability boundary match | Global versus online-block evaluation is a real implementation delta, not yet a proven failure; highest-priority differential | Official top-k values across 64-block boundaries, `-1` padding, learned sink ranges, prefill/decode shapes, tolerance |
| `hc_split_sinkhorn` | Split/scales/bases/20 iterations match the source formula; only ~1e-7 host evaluation-order delta | No logical bug found | TileLang exp/sigmoid/reduction differential and tolerance |
| Hadamard | 0 BF16-bit mismatches against an independent recursive Sylvester transform at width 128 | Ordering/formula hypothesis refuted | Exact CUDA package version and output differential; package is not pinned by checkpoint requirements |

## Minimum decisive external reproduction

Run this on an NVIDIA CUDA host supported by PyTorch >=2.10 and TileLang 0.1.8.
Record GPU model/driver/CUDA, PyTorch build, TileLang version, and the exact
`fast_hadamard_transform` version/commit. Import the official wrappers without
module substitution, run the CPU functions on serialized copies of identical
inputs, synchronize CUDA before timing/reading, and retain input/output hashes
plus raw comparison JSON.

The matrix must include:

- `act_quant`: blocks 64 and 128, inplace and returned-quant forms, E8M0
  scales, zeros, signed zero, saturation values, and scale boundaries;
- `fp4_act_quant`: block 32, inplace and packed forms, every midpoint/code,
  signed zero, saturation, and random checkpoint-like BF16 values;
- FP8/FP4 GEMMs: at least two K blocks, nontrivial row/output tiles, all
  production scale dtypes, and checkpoint-derived tensors where practical;
- sparse attention: top-k 1/63/64/65/128/640, `-1` padded tails, learned sink
  values, head count 64, dimension 512, and both prefill/decode shapes;
- Sinkhorn: HC=4, 20 iterations, checkpoint-derived scales/bases and stress
  logits;
- Hadamard: BF16 width 128 with the production normalization.

Exact equality is appropriate for packed quantizer bytes/scales when the
official path demonstrates it. For GEMM, sparse attention, Sinkhorn, and
Hadamard, derive tolerances from the retained official outputs rather than
inventing them in advance. Then regenerate the 43-layer artifact only if a
proven code change affects its graph.

## AutoFix disposition

- **Locally fixable now:** classification/provenance language can clearly say
  `official model source + CPU-translated kernels`; a differential harness can
  be prepared for a future NVIDIA host if desired.
- **Not locally fixable:** executing or retaining the required official
  CUDA/TileLang/FHT outputs. This host lacks the device, driver, CUDA PyTorch,
  TileLang, and FHT extension.
- **No implementation fix justified by current evidence:** do not rewrite the
  CPU GEMM/sparse/Sinkhorn merely to chase a host emulation's reduction order.
  Such a rewrite still cannot reproduce CUDA primitive order and would force
  another expensive artifact regeneration without closing the official gate.
- **Stage consequence:** the REREVIEW3 all-kernel differential stays open; an
  AutoFix loop on this machine cannot turn it into `clean-pass`. The separate
  four-p300c full-model residency and complete-TT gates are outside this report
  and remain unaffected.

## Commands/evidence collected

- Inspected the complete CPU runner, official `inference/kernel.py` and relevant
  `inference/model.py` call sites, plus `STAGE_REVIEW_REREVIEW2.md` and
  `STAGE_REVIEW_REREVIEW3.md`.
- Queried project PyTorch CUDA capability, module availability, device nodes,
  PCI devices, binaries, libraries, and kernel modules without touching TT
  devices.
- Attempted only the official Python kernel import; it failed before JIT at the
  absent TileLang dependency.
- Ran deterministic CPU-only value probes for all seven translations, including
  native PyTorch OCP conversions, source-block host emulations, explicit
  Sinkhorn, and an independent recursive Hadamard.
- No TT or NVIDIA device was opened, queried, reset, reserved, or profiled. No
  implementation file was modified.
