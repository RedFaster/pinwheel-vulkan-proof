# pinwheel-v6 — Vulkan Baseline (locked 2026-12-30; Q5_1/Q5_1 depth lock)

**Date:** 2026-12-30 (supersedes 2026-12-29 `q8_0/q5_1` 25K-only lock)
**State:** LOCKED baseline. Stock llama.cpp Vulkan backend, no custom kernels on the hot path, rails removed. V5 parked as a retired HIP relic.
**Doc role:** Engine doc for pinwheel-v6 — build number, commits, binary sha256, build and serving flags, baseline numbers, and measurements of the binary. Design rationale lives in DESIGN.md.
**Current KV lock:** **`q5_1` K / `q5_1` V** (`--cache-type-k q5_1 --cache-type-v q5_1`), replacing `q8_0`/`q5_1`.

## Model and engine under test

- **Model:** `Bienenelfe-Mini-IQ4_XS.gguf` (full sha256 `acd027eaba732127810321f9d0a3a41a91c5ed2e835edcea6163dfa926f42324`)
- **Engine:** Pinwheel v6 `bin/llama-server`, source `llama.cpp/` at `df263f8d224348370e1c5cd0cab7cd04c863f953` (b13758), verified clean; Vulkan ON, HIP OFF
- **Build number:** b13758 (`llama-server --version`: `version: 1.2.0-dev (build 1, commit df263f8)`); source `llama.cpp/` commit `df263f8d224348370e1c5cd0cab7cd04c863f953`; outer packaging commit `fa625e6221f54770b3eecbfe352c8673697d3d4a`
- **Build config:** `GGML_BUILD_TYPE=Release`, `GGML_VULKAN=ON`, `GGML_HIP=OFF`, `GGML_NATIVE=OFF`
- **Binary sha256:**
  - `bin/llama-server` (30,808 B loader executable): `e3cc49de91dbe2be479e6c28322dce9b91089d91c506caef137113b20b0d6990`
  - Dynamically linked engine libraries in `bin/` (because `llama-server` is a thin loader): `libllama-server-impl.so` = `6876a194b919f43437c4188f664a4237a060390a7f5393630e5a6f62200ad03e`, `libllama.so.1.2.0` = `5113493224b441e7b5b5c1cc41fc91f6de7071b0bc3e3db6bf14dc912ada24c8`, `libggml-vulkan.so.1.3.0` = `16383b8a7bbd35823578f07c59a7cff1767b61b5a0376c9ce230b0bdb9f8b365`
- **Backend / device:** Vulkan on RADV NAVI10 (RX 5700 XT, 8 GB, gfx1010-class RDNA1), `-dev Vulkan0`, `-ngl 99` full offload
- **Custom kernels:** None on the hot path (stock Vulkan backend kernels for this build)
- **Architecture / context:** `n_ctx_train = 262144` (256K native). 50 layers = **40 sliding-window (SWA) layers** (`n_swa = 513`, KV allocation capped at 768 cells/layer) + **10 full-attention layers**.

## Locked configuration (2026-12-30, verified)

### Canonical `llama-server` flags

```
llama-server -m Bienenelfe-Mini-IQ4_XS.gguf \
  -c <depth> -np 1 -t 11 -ngl 99 -dev Vulkan0 \
  -b 512 -ub 16 -fa on --cache-type-k q5_1 --cache-type-v q5_1 \
  -lv 4 --host 127.0.0.1 --port <port> \
  --jinja --reasoning-format deepseek --reasoning-budget -1 \
  (--reasoning off | --reasoning on --reasoning-effort <low|medium|max>)
```

| parameter | locked value | note |
|---|---|---|
| `-m` | `Bienenelfe-Mini-IQ4_XS.gguf` | IQ4_XS weights (~6,191.73 MiB on Vulkan0 + 66.41 MiB CPU_Mapped) |
| `-c` | sweep `25000`..`250000` (step 25K) | configured context depth; one `-c` per process |
| `-np` | `1` | single slot (`-np 2` from the early 8K/16K baseline is not used) |
| `-t` | `11` | CPU threads |
| `-ngl` / `-dev` | `99` / `Vulkan0` | full GPU offload on Vulkan0 |
| `-b` / `-ub` | `512` / `16` | batch / u-batch |
| `-fa` | `on` | flash attention |
| `--cache-type-k` / `--cache-type-v` | `q5_1` / `q5_1` | **both K and V are Q5_1** |
| `-lv` | `4` | log verbosity (sweep harness) |
| sampling | `temperature=1.0`, `top_p=0.99`, `top_k=128`, `seed=42` | request body |
| `max_tokens` / `n_predict` | `128` | request cap; all 40 cells finished early with `finish_reason="stop"` (never hit cap) |
| reasoning | per level `none`/`low`/`medium`/`max` | CLI (`--reasoning off` vs `--reasoning on --reasoning-effort ...`) AND request `reasoning_effort`, plus `--jinja --reasoning-format deepseek --reasoning-budget -1` |
| compute reserve rail | none on Vulkan | the compute-reserve env is HIP-only and is not applied on Vulkan; the good Vulkan matrix ran with no reserve env |

## Verified depth × reasoning matrix (2026-12-30, 40/40 OK)

**Protocol:** 10 depths (`-c` = 25,000 to 250,000 in 25,000 steps) × 4 reasoning levels (`none`, `low`, `medium`, `max`). Fresh `llama-server` process per cell (startup to `/health` 200 in 3.10–3.63 s), then exactly one non-streaming `/chat/completions` request per cell. Prompt = needle + 20 padding lines + numbered filler lines + question.

**Headline outcomes:**
- **Reliability:** **40/40 cells `OK`**, 0 OOM, 0 server failures, 0 aborts; all 40 `finish_reason="stop"`.
- **Needle accuracy:** **40/40 returned `ZX-4815-QQ`** (`content_preview` = `ZX-4815-QQ` on every cell, including 250K `max`).
- **Max context before OOM:** **none observed up to `-c` 250,000** (largest context tested). The grid stopped at 250K, just under native `n_ctx_train` = 262,144 — 262,144 itself was **not** directly tested in this matrix, so OOM limit is **>250,000 (untested between 250K and native 262,144)**.
- **Peak VRAM across all 40 cells:** 6,724.5 MiB minimum cell peak to **8,016.4 MiB** maximum (`ctx250000_max`, ~97.9% of an 8,192 MiB card). Peak GTT (shared/TTM) 167.8–464.6 MiB.
- **Prefill:** ~**462.3 t/s** mean at 25K tapering to ~**144.2 t/s** mean at 250K (`-c` depth). Prefill is essentially independent of reasoning level (<0.5% spread across the 4 levels at every depth).
- **Decode:** `low`/`medium`/`max` cluster tightly at ~**107 t/s** at 25K tapering to ~**26.4–26.6 t/s** at 250K. `none` is lower at shallow depth (84.93 t/s at 25K -> 24.78 t/s at 250K) because with reasoning off it answers in only **9 tokens** (see caveats).

### Per-depth results (all levels per depth)

`prompt_ms` is llama-server `timings.prompt_ms` (prompt-eval seconds; equals non-stream TTFT). VRAM/GTT columns are the max cell peak at that depth across the 4 levels.

| `-c` depth | actual `prompt_tokens` (range) | decode t/s (`none` / `low` / `med` / `max`) | prefill t/s mean (min–max) | `prompt_ms` s (min–max) | wall clock s (min–max) | peak VRAM MiB (max) | peak GTT MiB (max) |
|---:|---|---|---|---|---|---:|---:|
| 25,000 | 19,004–19,017 | 84.93 / 107.03 / 106.41 / 107.28 | 462.3 (461.2–463.1) | 41.05–41.23 | 41.2–41.6 | 7,035 | 412 |
| 50,000 | 39,004–39,017 | 68.02 / 80.20 / 82.45 / 81.57 | 374.9 (374.1–375.4) | 103.90–104.31 | 104.0–105.1 | 6,780 | 217 |
| 75,000 | 59,004–59,017 | 55.95 / 63.94 / 64.45 / 65.13 | 313.3 (312.8–313.7) | 188.12–188.65 | 188.3–189.5 | 7,224 | 228 |
| 100,000 | 79,004–79,017 | 47.73 / 53.90 / 54.49 / 54.89 | 269.4 (269.1–269.5) | 293.16–293.57 | 293.8–295.3 | 7,296 | 226 |
| 125,000 | 99,004–99,017 | 41.31 / 45.87 / 46.15 / 46.43 | 235.9 (235.5–236.2) | 419.11–420.45 | 419.4–422.4 | 7,513 | 215 |
| 150,000 | 119,004–119,017 | 34.65 / 39.60 / 39.85 / 39.72 | 209.3 (209.0–209.6) | 567.73–569.32 | 568.0–570.6 | 7,803 | 223 |
| 175,000 | 139,004–139,017 | 32.37 / 35.79 / 36.07 / 36.03 | 189.2 (189.1–189.2) | 734.82–735.08 | 735.2–737.4 | 7,648 | 220 |
| 200,000 | 159,004–159,017 | 29.85 / 32.25 / 32.37 / 32.35 | 172.1 (172.1–172.2) | 923.26–924.19 | 924.2–926.2 | 7,392 | 223 |
| 225,000 | 180,233–180,246 | 27.31 / 29.19 / 29.16 / 29.23 | 157.0 (156.9–157.1) | 1,147.59–1,149.05 | 1,148.0–1,151.5 | 7,415 | 172 |
| 250,000 | 201,483–201,496 | 24.78 / 26.64 / 26.36 / 26.49 | 144.2 (144.0–144.4) | 1,395.72–1,399.72 | 1,396.4–1,402.9 | 8,016 | 465 |

### Per-reasoning-level summary (across all 10 depths)

| level | decode t/s range (mean) | decode @25K -> @250K | prefill t/s range | wall clock s range | completion tokens (min/max/mean) | reasoning chars (min–max) | `content` |
|---|---|---|---|---|---|---|---|
| `none` | 24.78–84.93 (44.69) | 84.93 -> 24.78 | 144.33–462.95 | 41.2–1,396.4 | 9 / 9 / 9.0 | 0 | `ZX-4815-QQ` (40/40) |
| `low` | 26.64–107.03 (51.44) | 107.03 -> 26.64 | 144.36–462.03 | 41.5–1,398.1 | 36 / 63 / 46.7 | 70–154 | `ZX-4815-QQ` (40/40) |
| `medium` | 26.36–106.41 (51.78) | 106.41 -> 26.36 | 144.05–461.15 | 41.6–1,401.1 | 38 / 83 / 56.5 | 87–222 | `ZX-4815-QQ` (40/40) |
| `max` | 26.49–107.28 (51.91) | 107.28 -> 26.49 | 143.95–463.07 | 41.4–1,402.9 | 38 / 110 / 67.3 | 78–309 | `ZX-4815-QQ` (40/40) |

### KV cache and VRAM breakdown (from `server.log` of `max` cells)

Q5_1 KV is small on this SWA-hybrid model, which is why 250K fits on an 8 GB card:

| component | `-c` 25000 (`max` cell) | `-c` 250000 (`max` cell) | scaling |
|---|---:|---:|---:|
| Weights on Vulkan0 | 6,191.73 MiB | 6,191.73 MiB | fixed (CPU_Mapped extra 66.41 MiB) |
| Non-SWA KV, 10 full-attn layers (`K q5_1 + V q5_1`) | 91.88 MiB (45.94 + 45.94) @ 25,088 cells | 915.94 MiB (457.97 + 457.97) @ 250,112 cells | linear in context |
| SWA KV, 40 SWA layers, 768 cells each (`K q5_1 + V q5_1`) | 11.25 MiB (5.62 + 5.62) | 11.25 MiB (5.62 + 5.62) | **fixed** (window 513 -> 768-cell ring) |
| **Total KV buffers** | **103.13 MiB** | **927.19 MiB** | +824.06 MiB for 10x `-c` |
| Vulkan compute buffer | 1.51 MiB | 8.38 MiB | small; grows with batch workspace |
| Peak VRAM (process monitor) | 7,034.6 MiB | 8,016.3 MiB | includes Vulkan runtime/graph/workspace allocations |

### Measurement notes and caveats

1. **`-c` depth vs actual `prompt_tokens`:** `generate_prompt(c)` uses `lines_needed = c // 20` (`tpl = 20.0` estimated tokens/line), but each numbered filler line tokenizes to ~15.2–16.1 tokens, not 20. Actual `prompt_tokens` are therefore ~19.0K at `-c` 25K (~76% of `-c`), ~159.0K at `-c` 200K (~79.5%), and ~201.5K at `-c` 250K (~80.6%, slightly higher tokens/line once 4- and 5-digit sentence indices appear). Small ≤13-token differences across levels at the same `-c` come from `--jinja` chat-template rendering of reasoning settings. Any chart plotting against depth should state whether x is `-c` or `prompt_tokens`.
2. **Why `none` decode looks lower at 25K:** with `--reasoning off`, the model replies `ZX-4815-QQ` immediately in **9 completion tokens** (0 reasoning chars). llama-server `predicted_per_second` over a 9-token burst carries relatively larger fixed decode-start overhead than the 36–110-token generations of `low`/`medium`/`max`. At 250K all four converge toward ~25–27 t/s (attention/KV-scan bound).
3. **Wall clock is prefill-dominated:** at 25K wall is 41.2–41.6 s vs prompt eval 41.05–41.23 s; at 250K wall is 1,396.4–1,402.9 s vs prompt eval 1,395.72–1,399.72 s (decode adds ~0.1–4 s). `prefill_tok_s` and `decode_tok_s` are server-reported `timings.prompt_per_second` and `timings.predicted_per_second`; `ttft_ms` is `timings.prompt_ms` (prompt-eval ms, i.e. non-streaming TTFT, not end-to-end response time).
4. **Context ceiling:** 250K was the last grid point below `n_ctx_train` = 262,144; no OOM was encountered anywhere in 25K–250K, so the true OOM threshold lies above 250K (unprobed up to 262,144). At 250K, peak VRAM of 8,016 MiB leaves only ~175 MiB headroom on an 8,192 MiB device — deeper contexts could OOM. If you want the GPU to remain a usable display adapter, cap configured depth at 200K — that leaves roughly 800 MiB free after peak. The 250K number is the stress ceiling, not the daily driver.

## Files and provenance

- Source: `llama.cpp/` at `df263f8d224348370e1c5cd0cab7cd04c863f953` (b13758) — clone and check out that commit; the source tree is not distributed in this repo
- Build: `bin/` (Vulkan ON, HIP OFF)
- Harnesses: not distributed
- Reports: not distributed
- Prior 25K `q8_0/q5_1` context sweep: retained internally, not distributed
- Instrument doc (live worker binding, operating rules): retained internally, not distributed
- Design rationale: see DESIGN.md
