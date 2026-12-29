# Voltaire

Voltaire is a standalone inference engine suite, OpenAI/Anthropic HTTP API server, and tokenizer adapter layer built specifically for pairs of **16 GiB NVIDIA Tesla V100 SXM2 (SM70)** GPUs connected over NVLink. It runs **Qwen 4 35B-A3B**, **Mistral 5 Nano (32 GB LookAtMyQuant)**, and **Muse Glimmer 1.5 30B (+ DFlash)** with native CUDA virtual-memory elastic KV caches capable of scaling up to 1,048,576 positions without reloading weights.

This README starts with a **low-level engineering explanation** of how the engines, kernels, virtual-memory KV allocators, and serving pipeline work on SM70 hardware, followed by a **higher-level overview and setup guide**.

---

## Part 1 — Low-Level Engineering: How It Was Achieved

### 1.1 The Tesla V100 (SM70) Hardware Envelope

Every architectural choice in Voltaire comes from measured V100 SXM2 numbers rather than generic GPU assumptions:

| Operation (measured on 2× Tesla V100 SXM2 16 GiB) | Measured figure | Engineering consequence |
| --- | --- | --- |
| Local HBM2 large sweep | 762–867 GB/s (900 GB/s peak) | Reading weights is cheap; small kernels dominate wall time |
| Dependent load: local / peer NVLink / mapped host | 291 / 583 / 1,186 ns | Hide latency with high warp occupancy or fuse dependent stages |
| Peer sweep over NVLink / mapped host sweep | 22.9 / 9.8 GB/s | Send activations, never weights, across NVLink |
| Pinned host-to-device (H2D) copy | ~10 GB/s per card (~19.4 GB/s both) | Stream cold experts from pinned host slabs asynchronously |
| L2 cache / max shared memory per block | 6 MiB / 96 KiB | Rotate inputs >6 MiB when benchmarking; keep per-block SRAM ≤96 KiB |
| Kernel launch: stream / CUDA graph node | 2.1 / 1.27 µs | Graphs save <1 ms; fusing tiny stages saves an order of magnitude |
| Barrier inside one kernel (`grid.sync` / spin) | 0.83–0.86 µs | One wide multi-stage kernel beats hundreds of low-SM launches |
| Atomic exchange on peer card / system fence | 0.05 µs / 1.6 µs | Prefer stream events or fence-free epoch mailboxes over spin-fences |

Three hardware traps shaped the runtime:
- **Occupancy over launch count.** A Mistral 5 decode step reads ~4.7 GB of weights (~5.5 ms at HBM2 bandwidth) yet initially took 22–25 ms across ~940 launches—not because of launch overhead alone (~2 ms), but because tiny 1-block-per-row kernels left 79 of 80 SMs idle. Whole-card parallelization of readout top-k (559 µs → 36 µs) and 128K sparse-attention selection (1,619 µs → 808 µs, bit-identical) eliminated those bottlenecks.
- **Lazy module loading stalls resident work.** Under default `LAZY` loading, the first launch of a kernel—or a kernel needing more shared memory than a concurrently running kernel—serializes behind active work silently. Native binaries initialize eagerly (`CUDA_MODULE_LOADING=EAGER`), warm up attributes per device (`cudaFuncSetAttribute` tracked per GPU index, never a single process-wide static), and avoid `cudaFree` while resident streams are active.
- **Pageable `cudaMemcpy` ordering.** Copies from ordinary host memory can still be in flight when `cudaMemcpy` returns; non-blocking streams reading immediately afterward observe stale bytes. All uploads either run on the consuming stream or explicitly synchronize before handoff.

### 1.2 SM70 Arithmetic, Quantization, and Bit-Exactness

V100 lacks native INT8/BF16 Tensor Cores (`mma.sync` operates on FP16 inputs with FP32 accumulators) and lacks hardware FP8:

- **FP16 HMMA as an exact integer adder.** One HMMA step accumulates four FP16 products in FP32. Exhaustive verification over all 129,007,624 in-range accumulator states confirmed that integer dot products stay **bit-exact** whenever partial sums remain within `±2^24` (errors start only at `±2^24`). Small unsigned quantized digits `u` are encoded directly as `16 + u` in FP16, multiplied on the Tensor Core, and shifted back by subtracting a single multiple of the query sum.
- **No fast-math, fixed reduction order.** HMMA aligns products to the largest exponent and truncates below bit 24 rather than IEEE round-to-nearest. Regrouping an FP32 reduction tree or switching tile shapes flips last bits that autoregressive decoding amplifies into divergent tokens. Voltaire disables `--use_fast_math`, keeps fixed FMA/reduction order across solo decode, batched decode, and speculative verification passes, and enforces power-of-two row scales so single-row and multi-row decode paths match bit-for-bit.
- **Exact Cauchy-Schwarz shortlists.** Scoring 248,320 vocabulary rows in FP16/FP32 every step wastes bandwidth. Qwen 4 runs a strict 4-bit screen over packed head weights with an analytically derived Cauchy-Schwarz + summation-error margin (`models/qwen4/engine/src/lamq/screen_head.cuh`), then re-ranks only the handful of surviving rows exactly—guaranteeing the true argmax with deterministic lowest-ID tie-breaking.

### 1.3 Native CUDA Virtual Memory Management (Elastic 1M KV Cache)

Traditional static KV caches force an ugly trade-off on 2×16 GiB V100s: allocate fixed 256K slots and waste VRAM when only short chats are running, or allocate small slots and hard-fail when one agent hits a long session.

Voltaire implements demand-paged CUDA Virtual Memory Management (`core/kv_pages.hpp`, `core/kv_vmm.hpp`, `models/muse/elastic.hpp`, `models/muse/elastic_cuda.hpp`) directly over the CUDA Driver API:

1. **Contiguous 1M virtual address reservation.** At startup, each lane reserves a contiguous virtual address range sized for the full logical ceiling (`1,048,576` tokens) via `cuMemAddressReserve`, aligned to the GPU's `CU_MEM_ALLOC_GRANULARITY_MINIMUM` (2 MiB on V100). Attention kernels index simple flat pointers with zero indirection tables or paged-attention kernel rewrites.
2. **Demand-mapped 8,192-token grants.** Physical memory is allocated in 2 MiB chunks via `cuMemCreate`, mapped into the lane's virtual range via `cuMemMap`, granted RW access via `cuMemSetAccess`, and zeroed asynchronously. Capacity grows in `8,192`-token quanta (plus a `64`-token speculative draft guard) as prompts arrive or generations grow.
3. **Overlap-safe page-union accounting (`core/kv_pages.hpp`).** Because multiple tensor spans or adjacent lanes can share a 2 MiB physical page boundary, `vfkv::Plan::pages()` computes the exact union bitmask of every active span across all lanes on every resize. Shrinking or resetting one lane never unmaps a physical page still backing a neighbor's span. All allocation/map/access steps fail closed and unwind handles cleanly on OOM.
4. **LRU eviction and bounded pinned-host spill.**
   - While total active demand fits in the GPU pool (e.g., 832 Ki tokens across 6 lanes on Qwen 4, 792 Ki across 3 lanes on Mistral 5, 488 Ki across 4 lanes on Muse), concurrent lanes share physical VRAM elastically. Idle lanes retain warm prefixes until another lane needs pages, at which point the least-recently-used idle lane is trimmed or parked.
   - When a single long turn exceeds the GPU-resident pool (up to 1,048,576 tokens), the scheduler waits for other active turns to drain, evicts idle lanes, and spills overflow pages onto pinned host memory (`CU_MEM_LOCATION_TYPE_HOST_NUMA`, node 0) mapped seamlessly into the exact same GPU virtual address space. Once the turn ends, host pages are unmapped and the pool returns immediately to multi-lane VRAM operation—with zero process restarts.

### 1.4 Engine Internals

#### Qwen 4 35B-A3B (`models/qwen4/engine/src/`)
- **Parallelism & weights:** Tensor-parallel across both V100s (TP2 over NVLink, `twin.cuh`). Loads ISTA GSQ-RCO `Q4_K_S` quantized weights alongside `Q8_0` Per-Layer Embeddings (PLE), plus optional refusal/behavior steering vectors (`VF_STEER`).
- **Hybrid mixer + sparse attention:** Combines Gated DeltaNet recurrence (`gdn.cuh`, `gdn_split/`) with QSA sparse attention (`qsa/`) and adaptive integer index selection.
- **56-row decode specialization & width-7 drafting:** Up to 6–8 concurrent lanes verify speculative drafts (`draft.cuh`, lookup + MTP proposal) in one wide batched pass. Transposed-grid decode kernels reuse activations in shared memory across warps for the exact multi-row verification shape.
- **Private vision sidecar (`serve/qwen4_vision_worker.py`):** Encodes inline base64 images out-of-process into a mode-`0600` memory-mapped `PictureRing` (`O_NOFOLLOW`, `flock`-protected). The worker reserves all rows for a multi-image request atomically (`write_batch`) and holds them until the engine consumes prefill or cancels, passing 3D mRoPE span metadata (`mrope <delta> <n> ...`, bounds-validated in `main.cu`) over the pipe.

#### Mistral 5 Nano (`models/mistral5/`, `kernels/`, `tools/loader/`)
- **Pipeline split & hot/cold expert streaming:** Runs as a 2-stage pipeline across the two V100s, split at layer 40 (`hot_wide256_cut40.json`). Because the 32 GB LookAtMyQuant checkpoint exceeds 32 GiB combined HBM2 once KV and scratch are accounted for, `tools/loader/loader.cuh` places the hottest compressed RTR/codebook experts in a 256-byte-aligned VRAM slab and keeps remaining cold experts in a single read-only pinned host buffer, streaming misses asynchronously into a 320-slot GPU ring over PCIe H2D.
- **Side-stream overlap:** Routed experts execute on a dedicated non-blocking side stream (`core/core.hpp::Stage::run_split`) concurrently with the attention/GDP mixer and shared expert on the home stream, synchronized by lightweight CUDA events.
- **Fused GDP + whole-card DSA:** `kernels/gdp/` fuses BF16-rounded read/norm, Paley-rotated projections, and delta-rule recurrence with exact state mark/rollback (`gdp_pass.cuh`) for rejected drafts. `kernels/dsa/` runs whole-card FP8-quantized sparse attention with HMMA QK/PV tiles and a chunked 64 KiB shared-memory bitset in `cut_gap_kernel` so 1M-token contexts stay strictly within V100's 96 KiB shared-memory limit.
- **Adaptive speculative drafting:** `core/pointer_draft.hpp` switches per step between prompt-suffix copy drafting (fast on code edits and repeated spans) and the optional LookAtMyQuant multi-token prediction head (`kernels/tail/mtp_head.cuh`) on novel text, verified under a single bit-identical 1–8 row grouping rule.

#### Muse Glimmer 1.5 30B (`models/muse/`)
- **DFlash tree speculation & dual-lane prefill:** Pairs the `UD-IQ4_XS` target model with a `Q4_K_M` DFlash drafter (`draft.cuh`) verifying speculative token trees in one target pass, while a second reading lane (`STRIPE`, `setup_lane`) prefills arriving prompts concurrently alongside active decode.
- **Constant-scratch 1M prefill:** `read_segment()` scales global-attention prefill segment length with sequence position (`SEG` → `2*SEG` → `4*SEG` → `8*SEG`) so 1M-token prefills keep the same workspace footprint as 128K.
- **Audited SM70 SASS binary patcher (`models/muse/chain/patch_parts_v13.py`):** After `nvcc` links the binary, the build script locates the embedded uncompressed SM70 CUBIN inside the ELF and patches specific GV100 cache eviction hints (`ef`, `el`, `stream`, `attn_ef`) directly on the `chain` kernels, then disassembles and audits the output with `nvdisasm`. The hardware zero-detect instruction (`LDS.U.128.ZD`) is explicitly banned (`ZD=0` enforced at build time) after staggered-run testing proved it returned corrupted tokens; Muse instead tests four-word tiles in software (`attn.cuh`, `read.cuh`) at identical speed.
- **Elastic KV + voice budget handshake:** Implements `voice <gpu0_mib> <gpu1_mib>` over the pipe so a local supervisor can reserve VRAM for concurrent speech workers while Muse shrinks its elastic KV pool cleanly or replies `voice busy` if active turns need the memory.

### 1.5 Pipe Protocol, API Server, and Tokenizer Adapters

The Python serving layer (`serve/` for Qwen 4 & Mistral 5; `muse/serve/` for Muse) talks to every native binary over a single persistent, newline-delimited `stdin`/`stdout` pipe (`backend_pipe.py`) with zero HTTP/gRPC overhead inside the CUDA process:

- **Capability negotiation:** After both GPUs finish loading weights, the engine prints a single `caps` line (`caps cancel join reject prefix steer vision elastic voice`). The server exposes readiness on `GET /health` only after `caps` arrives, preventing clients from queueing work onto a dead or still-loading binary.
- **Request & control lines:** Requests send `<slot> <len> <id_0> ... <id_{n-1}> <max_new> [temp top_p top_k seed] [steer <share>]`, preceded by `<slot> mrope ...` for vision inputs. Cancellation sends `<slot> cancel`; admission/runtime errors return `<slot> reject <reason>` without tearing down other live slots; stream completion sends `<slot> end [stop|length|cancel]`.
- **Best-fit routing & prefix affinity:** `PipeBackend` routes requests to the smallest eligible slot (respecting optional role reservations such as `architect`, `coder`, `reviewer`) and prefers free slots whose chunk-aligned warm prompt prefix matches the incoming request. `AgentPool` (`serve/agent_pool.py`) coordinates multi-agent elastic context budgets and releases its admission lock during profile/layout switches so `/v1/monitor` and concurrent rejections never stall.
- **Exact stream-vs-final tokenizer parity:**
  - `serve/chat_qwen4.py` wraps Qwen 4's official `tiktoken`-based encoder (`encoding_qwen4.py`), incremental UTF-8 decoders with end-of-stream `flush()`, reasoning-effort mapping (`off`/`low`/`high`/`xhigh`), and truncated-tool-call salvage.
  - `serve/chat_mistral.py` uses the MIT-licensed LookAtMyQuant Tekken BPE implementation (`third_party/lamq/tokenizer.py`), handles prefilled `<think>` prompts via `parser_for_prompt()`, and passes 29/29 synthetic `mistral-common` parity fixtures (`serve/fixtures/mistral/`).
  - `muse/serve/chat_muse.py` renders Muse's verified Jinja template (`tokenizers` + `jinja2`), supports mid-turn `system` notes (`late_system = True`), defaults sampling-capable runs to `(temperature=1.0, top_p=0.95, top_k=64)`, and guarantees streamed deltas match `final()` identically.
- **Hardened defaults:** Loopback-only binding (`127.0.0.1:8082`), constant-time byte-safe Bearer / `x-api-key` auth (non-ASCII headers return `401`, never `500`), explicit `--allow-switch` gating on loopback, `O_NOFOLLOW` + owner checks on live monitor/picture files, and transactional engine-switch rollback that restores the previous worker or exposes explicit `503` recovery state.

---

## Part 2 — Higher-Level Overview & Quick Start

### 2.1 What Voltaire Is (In Plain English)

Voltaire turns an inexpensive pair of **16 GiB Tesla V100 SXM2** GPUs (32 GiB total HBM2 with fast NVLink interconnect) into a fast, private, OpenAI- and Anthropic-compatible local inference server for coding agents and chat tools.

Instead of relying on a generic framework that leaves half the V100 idle or forces fixed memory partitions:
- **Each engine is hand-tuned for SM70:** Custom CUDA kernels, speculative decoding, and NVLink/PCIe streaming keep both GPUs saturated across single-user interactive coding and multi-agent bursts.
- **Context memory balloons and shrinks automatically:** When you run one deep coding agent, its KV cache expands seamlessly up to 1,048,576 tokens (spilling cleanly to pinned host RAM if it outgrows VRAM). When helper sub-agents spin up beside it, the shared pool divides VRAM dynamically without restarting the engine or dropping warm prefixes.
- **Drop-in API for modern tools:** Point Claude Code, OpenCode, or any OpenAI SDK client at `http://127.0.0.1:8082`. Voltaire translates both `/v1/chat/completions` and `/v1/messages` (including tool calling, thinking/reasoning blocks, streaming SSE, and `/v1/messages/count_tokens`) into the exact token format each model expects.
- **Clean open-source scope:** This repository ships the original inference engines, standalone HTTP API server, tokenizer adapters, build scripts, and CPU test suite under **AGPL-3.0-only** (with a narrow CUDA Section 7 linking permission). Model weights, upstream vocabularies, and separate agent/web frontends remain external.

### 2.2 Engines

| Launcher | Model | Concurrency and context |
| --- | --- | --- |
| `qwen` | Qwen 4 35B-A3B, ISTA `Q4_K_S` + `Q8_0` PLE | 6 lanes, shared elastic KV pool of 832 Ki tokens |
| `qwen-fixed` | Same weights, fixed slot allocation | 6 fixed slots: 256, 128, 128, 64, 64, and 32 Ki tokens (role-reservable) |
| `mistral` | Mistral 5 Nano, LookAtMyQuant 32 GB | 3 lanes, shared elastic KV pool of 792 Ki tokens |
| `muse` | Muse Glimmer 1.5 30B `UD-IQ4_XS` + DFlash `Q4_K_M` | 4 lanes, 128 Ki default (optional 256 Ki / 1,048,576 elastic window) |

One Ki token is 1,024 tokens. Qwen and Mistral elastic layouts allow a solo request to reserve up to 1,048,576 positions; Muse supports `--window 262144` or `--window 1048576` (the 1M Muse window uses CUDA host NUMA spill). These are allocation ceilings—actual long-context retrieval quality, throughput, and concurrency depend on the workload.

### 2.3 Requirements & CPU Verification

- **Host:** Linux `x86-64-v3` (AVX2, FMA, F16C), C++20 toolchain, `binutils`, OpenMP, OpenSSL 3 dev headers, Python 3.13+, Bash.
- **GPU builds:** CUDA 12.8 with SM70 support, cuBLAS/cuBLASLt, CUDA driver library (`libcuda`), and `nvdisasm` on `PATH`. Muse also needs CMake and the pinned `llama.cpp` `ggml-base` static/shared library. Verified build host used driver `570.133.20` and ~74 GiB host RAM.
- **Topology:** Verify bidirectional NVLink peer access (`nvidia-smi topo -m`) and pinned-memory limits (`ulimit -l`) before loading models. Engines use visible GPU indices `0` and `1`; run one server at a time.

Run the weight-free CPU test suite first to verify the C++ KV allocators, admission/rollback logic, pipe backend, HTTP API, and comparison tools:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
bash scripts/test-cpu.sh --core
```

Runtime-only dependencies live in `serve/requirements.txt` and `muse/serve/requirements.txt`. External weights and vocabularies are kept outside this tree and verified by SHA-256 via [scripts/assets.py](scripts/assets.py) before installation. Read each upstream model's license terms before downloading.

### 2.4 Build & Launch Recipes

#### Qwen 4

Allow ~41 GiB for weights (the engine uses only shard 1 of the ISTA GGUF plus the separate PLE table):

```sh
Q="$HOME/weights/qwen"
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf \
  --revision 5b8788d17dd22efd7ba0b78c05ac2d02ce35a121 --local-dir "$Q"
hf download strata-engine/Qwen4-35B-A3B-Strata Qwen4-35B-A3B-PLE-Q8_0.gguf \
  --revision 7075570aadec5c33168c9295521d032bc2b83c48 --local-dir "$Q"
hf download Qwen/Qwen4-35B-A3B encoding_qwen4.py tiktoken.model tokenizer_config.json \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --local-dir "$Q/tokenizer"
python scripts/assets.py qwen --weights "$Q" --from-dir "$Q/tokenizer"
bash scripts/build.sh qwen
python voltaire.py qwen --weights "$Q"
```

Use `qwen-fixed` in both `scripts/build.sh` and `voltaire.py` to use fixed role-reserved slots (`architect`, `coder`, `coder`, `reviewer`, plus two shared slots; pass `slot_role` in the request). The default launcher runs text-only; see [docs/verification.md](docs/verification.md#optional-qwen-vision) for enabling the optional vision worker.

#### Mistral 5 Nano

Allow ≥60 GiB for the checkpoint, tiled `.vft` experts, and scratch space:

```sh
M="$HOME/weights/mistral"
hf download shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB \
  --revision 66184480ae4c01e36f1dd64ef2a337d15a9fa511 --local-dir "$M/model"
JOBS=3 bash scripts/build.sh mistral
bash scripts/prepare-mistral.sh "$M"
python voltaire.py mistral --weights "$M"
```

To enable the optional multi-token prediction (MTP) draft head alongside copy drafting:

```sh
hf download shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-mtp --include 'mtp_rtr2/*' \
  --revision bb917fdd559bc4bad4f8eaef09a38ed331a9fea0 --local-dir "$M/mtp"
python scripts/assets.py head --weights "$M"
python -I models/mistral5/head_prepare.py "$M/mtp/mtp_rtr2" "$M/mtp/w"
python voltaire.py mistral --weights "$M" --head
```

#### Muse Glimmer 1.5

Allow ~17 GiB for the target and DFlash draft weights. Build `libggml-base.a` from the exact pinned `llama.cpp` revision (`models/muse/ggml.sha256` verifies header hashes and `patch_parts_v13.py` audits SM70 SASS with `ZD=0`):

```sh
U="$HOME/weights/muse"
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf \
  dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --revision 3fd47b689ebdc2e160b537717cae869a85e1811a --local-dir "$U"
hf download unsloth/Muse-Glimmer-1.5-30B tokenizer.json \
  --revision a3695f989bc94d62ae63c59293f28e53c0a186de --local-dir "$U"
python scripts/assets.py muse --weights "$U" --from-dir "$U"

L="$PWD/vendor/llama.cpp"
git clone https://github.com/ggml-org/llama.cpp.git "$L"
git -C "$L" checkout --detach 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098
cmake -S "$L" -B "$L/build" -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$L/build" --target ggml-base -j2
GGML="$L/ggml" GGML_LIB="$L/build/ggml/src/libggml-base.a" bash scripts/build.sh muse
python voltaire.py muse --weights "$U"
```

Pass `--window 262144` or `--window 1048576` to `voltaire.py muse` to raise both engine and server context ceilings. The chat template is extracted and verified directly from the target GGUF.

### 2.5 Sending a Request

Wait for `GET /health` to return HTTP `200`, then send a streaming OpenAI (or Anthropic `/v1/messages`) request:

```sh
url=http://127.0.0.1:8082
curl -fsS "$url/health"
model=$(curl -fsS "$url/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -fsSN "$url/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"temperature\":0,\"max_tokens\":64,\"stream\":true}"
```

Expect SSE `data:` chunks, a finish reason, and `data: [DONE]`. Use `temperature: 0` for Qwen 4 and Mistral 5 (greedy engines); Muse supports full sampling (`temperature`, `top_p`, `top_k`, `seed`).

### 2.6 Privacy, Operations, and Troubleshooting

- **Single-user boundary:** Run one trusted user per server process. Mistral 5 can reuse matching prefix history across conversations within the same process; separate users require separate processes and directories.
- **Safe defaults:** The server binds to `127.0.0.1:8082` with monitoring, request recording, steering vectors, vision workers, and manual engine switching disabled. An example systemd unit is in [serve/deploy/voltaire.service](serve/deploy/voltaire.service).
- **Network binding:** Binding to any non-loopback address requires `--api-key-file PATH` (nonempty bearer key) and disables `--monitor` and `--allow-switch`. Place a TLS reverse proxy in front of the plain-HTTP listener and never expose administrative routes.

| Symptom | What to check |
| --- | --- |
| Missing tokenizer or digest mismatch | Confirm the pinned revision and source directory, then re-run `scripts/assets.py`. |
| Engine exits before `/health` is ready | Check stderr for the first native error; verify 2 visible V100s, NVLink peer access, free VRAM, and exact weight hashes. |
| Qwen rejects requested capacity | Match launcher and binary: elastic `qwen` requires `1048576` positions; `qwen-fixed` uses `262144`. |
| Muse fails to allocate host KV | Verify NUMA node 0 and CUDA host VMM support, or start with the default 128 Ki window. |
| Mistral rejects an expert file | Re-run `scripts/prepare-mistral.sh` against the verified manifest and checkpoint. |
| HTTP 429 or 503 | Shorten the request or wait for a lane; after a failed switch, check `/health` before retrying. |

### 2.7 License, Scope, and Third-Party Notices

Copyright © 2026 Voltaire contributors.

The original Voltaire inference engines, standalone inference API, tokenizer adapters, build tools, documentation, and tests are licensed under the **[GNU Affero General Public License, version 3 only](LICENSE)** (`AGPL-3.0-only`). Native CUDA files referencing [CUDA-EXCEPTION.md](CUDA-EXCEPTION.md) carry that narrow additional permission under AGPLv3 Section 7 for linking specified unmodified NVIDIA CUDA components. Voltaire is provided without warranty.

The public release consists of the files marked `-export-ignore` in [the release manifest](.gitattributes). Separate agent harnesses, web frontends, and unrelated repositories are excluded and no rights to them are granted here. See [THIRD_PARTY.md](THIRD_PARTY.md) for upstream MIT-licensed components (LookAtMyQuant Mistral tokenizer, ggml quantization tables) and external asset provenance. If you run a modified version for remote network users, see AGPLv3 Section 13 and [docs/verification.md](docs/verification.md#offering-source-to-users).
