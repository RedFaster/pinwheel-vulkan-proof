# pinwheel-v6 — Design notes

## Historical engineering notes (why this baseline)

- **ngram speculation:** on padding-heavy ZX prompts it appeared to give +92–300% decode, but the clean-prompt control reversed that — every ngram variant regressed (−2.3% to −23.5%) once repeated padding lines were removed. The control prompt was the needle + 20 padding lines + numbered filler sentences to `c // 20` lines + question used in the 25K–250K matrix, which retrieved `ZX-4815-QQ` 40/40 at all depths. **ngram speculation is rejected for the V6 baseline.**
- **u-batch behavior (earlier sweeps):** `ub=1` is a hard boot failure (`GGML_ABORT` in batch splitting); decode is flat from ub2–128; prefill/TTFT improve monotonically with u-batch in short-context sweeps (best at ub128 there), while **ub16** remains the locked baseline choice for VRAM headroom at deep context (validated to 250K with Q5_1/Q5_1 KV).
- **Rail A/B:** both 512 MiB cutouts were throughput-neutral at 40K (decode 78.49 vs 78.08) and were removed from the locked build. On 2026-12-30 the compute reserve (HIP-only) was also removed so Vulkan launches match the matrix environment.
