# Strata + Qwen4 on RTX 3090 Ti and an AVX-only Xeon

**Test date:** 2026-12-05 (UTC). **Scope:** startup and a small text/OCR smoke test, not a throughput or OCR-quality benchmark.

## Setup

- Intel Xeon E5-2650 (AVX but no AVX2/FMA/F16C), NVIDIA RTX 3090 Ti (Ampere, SM86).
- Strata 0.2.28 / Control 0.1.75.0; CUDA engine 0.1.74. The stock and native engines use the [v0.2.26 source](https://github.com/Niko1221/Strata/tree/v0.2.26), commit `119f81f2eff98c9a4516fe563c90cb51ff9fd9f3`.
- Qwen4-35B-A3B UD-IQ4_XS; prepared trunk 19,922,402,432 bytes, 1,021 tensors, 40 layers. Original second GGUF shard for PLE; CPU image projector, 4 threads.
- 4,096-token context and prefill chunk, INT8 KV cache, `--spec 2`, automatic expert cache, 512 MiB VRAM reserve, no conversation cache. One slot, loopback-only, offline. The live test process had a 42 GiB memory cap.
- Native build: GCC 13, CUDA 13.3.33, Ninja. Key CMake settings: `STRATA_ISA_FLOOR=avx`, `STRATA_PORTABLE=OFF`, `STRATA_ENABLE_CUDA=ON`, `STRATA_GEOMETRY=q4_lite`, `STRATA_NATIVE_EXPERTS=ON`, `CMAKE_CUDA_ARCHITECTURES=86`. No emulator; the stock vision helper and the same model data were used unchanged.

## Procedure and acceptance

1. Stock CUDA engine: test startup with the prepared model and projector.
2. Native AVX1 without weights: hide GPU, check runtime dependencies and launch with native pack metadata only.
3. Native AVX1 with CUDA: start the model, send one exact-answer text prompt and one image of a synthetic delivery note. Text passes only if the answer is `READY`; image fields are order reference `00018427`, job number `20670183`, delivery date `04.12.2026`, and weight `150.5` kg. Dates and decimal notation are normalized; leading zeros must be preserved.
4. Restore the existing model service after the bounded test and verify it answers an actual prompt.

## Results

| Run | Result |
| --- | --- |
| Stock CUDA engine | RTX 3090 Ti detected and vision projector loaded (~2.8 s). The engine exited with code 2 at the [AVX2/FMA/F16C check](https://github.com/Niko1221/Strata/blob/v0.2.26/engine/src/program/generate.cpp#L5585-L5595), before the API accepted requests. Text, OCR and throughput: not measured. |
| Native AVX1 without weights | Build succeeded. CUDA libraries resolved; the engine selected AVX1 CPU expert kernels and recognized the native IQ pack metadata with the GPU hidden. This did not test inference. |
| Native AVX1 with RTX 3090 Ti | Passed the instruction check, detected SM86, loaded the image projector in 2.8 s, probed PCIe at 5.8 GB/s host to device, selected AVX1 expert kernels, and loaded 496 native projection matrices (1,500.66 MiB). The API was not ready within the 95-second startup budget. The harness stopped the engine. Neither inference request was sent. |

**Native run timeline (UTC):** window opened 22:14:57; engine child started 22:15:15; restore requested 22:16:33; Gemma verified at 22:16:46 (109 seconds from the start marker). Gemma returned the expected `READY` in 0.22 s after restoration, the local test port was closed, and the fallback timer was canceled. The process exited with status 130 after the intentional stop; that status is not evidence of an engine crash. No AVX2 error, CUDA OOM, or inference correctness failure was observed in the native run. The reason initialization exceeded the budget was not isolated.

**Conclusion:** The native build removes the stock CPU instruction barrier on this hardware. It does **not** yet establish working Qwen4 generation, OCR accuracy, or throughput. A follow-up should instrument startup after the dense projection load and time it separately from generation before comparing with Gemma. No production documents, host addresses, credentials or raw service logs are included.

**Reproducibility:** native engine SHA-256 `00dc54ac8e563b4631193bb4e01806d7b1c58a867bcdc361c5bf94c1c9a11a95`; image projector SHA-256 `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`; synthetic JPEG SHA-256 `9939a17dd05166a81fb268026c1d1961774fee46c71d78edc8c16a70444d934a`.

