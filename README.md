# mac-ocr-models

Core ML (FP32 `.mlpackage`) conversions of the [Pleias-OCR](https://huggingface.co/PleIAs/Pleias-OCR) networks, plus the pipeline configs, for [mac-ocr](https://github.com/chadlyb/mac-ocr). mac-ocr pulls this repo in as a git submodule. Its `tools/make_model_bundle.sh` compiles these into the `.mlmodelc` bundle that the app and CLI load.

| Path | What |
|---|---|
| `coreml/fp32/*.mlpackage` | the 14 networks, converted from the upstream PyTorch weights (FP32) |
| `coreml/models.json` | I/O spec (names, shapes, dtypes) the Swift backend checks against |
| `config/` | upstream pipeline configs, unchanged: `manifest.json`, `vocabs.json`, math configs, `pregate_v0.json`, `accept_v2.json`, `rel2_gemb.npy` |
| `MODEL-README.md` | upstream model card, unchanged |
| `conversion/` | the conversion scripts and the hash-locked Python env (`uv.lock`) used to produce `coreml/` |
| `embedding/` | the semantic-search model: IBM `granite-embedding-97m-multilingual-r2` (Apache-2.0) with 8-bit weights (per-channel int8, FP16 compute) as an `.mlpackage`, its `tokenizer.json` byte for byte, `embedding.json`, `LICENSE`. `weights/weight.bin` (98 MB) is stored as `weight.bin.part-a…b` to stay under GitHub's 50 MB warning; `tools/make_embedding_bundle.sh` joins them and checks `embedding/weight.bin.sha256` before compiling |
| `SHA256SUMS` | hash of every file here; CI checks it with `shasum -a 256 -c SHA256SUMS` |

Upstream: Hugging Face `PleIAs/Pleias-OCR`, commit `1b64b7684b082493708657aab7dd6fb39103ef70`, MIT. See `PROVENANCE.md` and `LICENSE`.

Parity: on every recorded ONNX call of the mac-ocr test fixtures (267 calls), these FP32 models give the same CTC argmax on every line and the same detection masks, with a maximum float difference of 1.8e-4. The fixtures themselves are not in this repo.
