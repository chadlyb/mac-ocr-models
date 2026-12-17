---
license: mit
library_name: onnxruntime
pipeline_tag: image-to-text
tags:
- ocr
- document-parsing
- layout-analysis
- table-recognition
- handwriting-recognition
- formula-recognition
- onnx
- pytorch
- safetensors
- cpu
- gpu
language:
- multilingual
datasets:
- PleIAs/synth-ocr
---

# Pleias-OCR

**Pleias-OCR** is a 28 million parameters MIT-licensed modular OCR system centered on a 2.8M-parameters Latin line recognizer. It sets a new state-of-the-art among the emerging category of tiny OCR models on standard benchmarks like OlmOCR (74%), OmniDocBench or OmniParseBench, with particularly strong performance on math, handwritten and complex document layout types.

Pleias-OCR is fast to run on CPU and ported to onnx for edge inference on the phone. It can also be scaled for massive processing on GPU, attaining more than 50 pages/seconds on a standard H100. Every module is trained from scratch on synthetic documents — partly released under [PleIAs/SYNTH-OCR](https://huggingface.co/datasets/PleIAs/SYNTH-OCR). 

An additional release, [Pleias-OCR-Extended](https://huggingface.co/PleIAs/Pleias-OCR-Extended), extends the same system with specialist readers for non-Latin handwriting, sheet music, and historical scripts.

---

## Quickstart

Install the inference package:

```bash
pip install onnxruntime numpy opencv-python-headless pillow huggingface-hub
```

### 1. CPU Inference (Pure FP32 ONNX, Zero PyTorch)

```bash
python infer_cpu.py samples/ --threads 4 --out out_cpu/
```

Or in Python:

```python
import sys
from huggingface_hub import snapshot_download

model_dir = snapshot_download("PleIAs/Pleias-OCR", allow_patterns=["pleias_ocr/*", "pleias_ocr/**/*", "onnx/*"])
sys.path.insert(0, model_dir)
from pleias_ocr import PleiasOCR

ocr = PleiasOCR(f"{model_dir}/onnx", threads=4, device="cpu")

res = ocr.predict_file("samples/08_english_scientific_math.jpg")
print(res["markdown"])          # Markdown with HTML tables and LaTeX formulas
doc = res["json"]               # Structured elements in reading order with bboxes, roles, and table cells
```

Running headers, footers, and page numbers are always kept in `res["json"]` and omitted from Markdown by default; pass `include_furniture=True` to retain them in Markdown.

### 2. High-Throughput GPU Inference (Cross-Page Batched ONNX + CUDA)

Install `onnxruntime-gpu` instead of `onnxruntime`:

```bash
pip install onnxruntime-gpu
python infer_gpu.py samples/ --batch-size 8 --out out_gpu/
```

```python
from pleias_ocr import PleiasOCRGPU

with PleiasOCRGPU("onnx/", det_bs=4, cpu_threads=8) as gpu_ocr:
    results = gpu_ocr.predict_files(["samples/01_dutch_multicol.jpg", "samples/08_english_scientific_math.jpg"])
```

### 3. Native PyTorch Inference (CUDA / MPS / CPU, `.safetensors`)

```bash
pip install torch safetensors
python infer_torch.py samples/ --device auto --out out_torch/
```

All 12 `.safetensors` checkpoints in `torch/` can also be loaded directly for domain finetuning.

---

## Evaluation

All CPU/modular rows below are evaluated without text-layer shortcut using each benchmark's official scorer. 

| Model | Params | Runs on | olmOCR-bench | OmniDocBench v1.6 | OmniParseBench |
|---|---:|---|---:|---:|---:|
| **Modular OCR systems (pure image)** | | | | | |
| **Pleias-OCR v2.0.0** | 28.3M | CPU / GPU | **74.2** | **70.9** | 73.5 |
| OCRia-nano-1.0 | 8.1M | CPU | 54.7 | 51.7 | 30.7 |
| Indra 1.2 | 17M | CPU | 67.1 | 66.7 | **74.7** |
| OCRia-nano-1.5 | 32.0M | CPU | 56.4 | 56.8 | 65.1 |
| Nemotron OCR v2 ¹ | 84M | GPU | 29.2 | 29.8 | 24.0 |
| **Vision-language models (reference)** | | | | | |
| Granite-Docling V2 | 540M | GPU | 72.0 | 83.2 | 63.3 |
| LightOnOCR-3 0.8B | 0.8B | GPU | 74.3 | 88.4 | 48.4 |
| PaddleOCR-VL 1.8 | 0.99B | GPU | 82.1 | 97.0 | 80.7 |


## Components

<p align="center">
  <img src="assets/pleias_ocr_architecture.png" alt="Pleias-OCR v2.0.0 modular architecture (28.34M total, 19.5M print, 8.3M plain Latin)" width="100%"/>
</p>


A page passes through six modular stages:

| Stage | Module (`onnx/` & `torch/`) | Params |
|---|---|---:|
| Orientation | `orient2_page` + `orient2_line` (90°/180°/270° classifiers) | 0.82M |
| Detection | `det` (`DetFast m3_p2`: stride-2 slanted quads + 10 region classes) | 0.23M |
| Routing | `route_v2` (page-level Transformer: 4 scripts, non-text, handwriting, math) | 0.46M |
| Printed recognition | `rec_base` (2.79M), `rec_cjk` (2.87M), `rec_rtl` (1.26M), `rec_world` (1.46M) | 8.38M |
| Formulas | `math1d_v2` (H=96 1D encoder-decoder to LaTeX, 2,048-piece BPE, KV-cache) | 5.05M |
| Structure & tables | `rel2` (`RelV2Geo` + `log_hjml` decoder: reading order, blocks, roles, table spans) | 3.99M |
| Handwriting *(lazy)* | `rec_hw_latin` (`v11 d=320`, 8.84M) + `linenet_v4` (0.57M) | 9.41M |
| **Total** | **Active on plain Latin print: 8.3M · Active on all print: 19.5M** | **28.34M** |

The handwriting specialist (`rec_hw_latin` + `linenet_v4`) loads lazily only when the router detects handwritten lines, adding zero memory or compute cost on printed pages.

---

## License

MIT License.
