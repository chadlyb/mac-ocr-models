# Provenance

## Source
- Hugging Face `PleIAs/Pleias-OCR`, pinned commit `1b64b7684b082493708657aab7dd6fb39103ef70`, license MIT (model card metadata).
- Every upstream file was checked on download: LFS files by sha256 against the Hub's LFS oid, and the other files by git blob id.
- The conversion read the upstream **safetensors** weights (data-only), with no `trust_remote_code` and with the Hub offline. The upstream Python was reviewed before it ran. The local hardening patches removed its network fallbacks and its pickle loaders.

## Conversion
- Tools: coremltools 9.0, torch 2.15.0, numpy 2.5.5 and onnxruntime 1.32.0 (used for the parity reference), under Python 3.12. The full hash-locked environment is `conversion/uv.lock`.
- Method (`conversion/convert_coreml.py` and `conversion/coreml_wrappers.py`):
  1. Thin torch wrappers reproduce each ONNX graph's I/O contract.
  2. The wrappers are traced with `torch.jit.trace` and converted to mlprogram with RangeDim flexible shapes, at FP32.
  3. FP16 builds were rejected: they changed 1–5% of lines' CTC argmax and gave no speed-up.
- The scripts are kept for reproducibility. They expect the reference environment's paths (`OUT` and the model dir at the top of `convert_coreml.py`); adjust those to rerun.

## Files copied unchanged from upstream
`config/*` and `MODEL-README.md` (upstream `onnx/<file>` and `README.md`). They were byte-compared against the verified download.
