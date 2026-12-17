"""Convert the Pleias-OCR torch models (pinned safetensors + reviewed models.py) to Core ML mlprograms.

Run ONLY via the locked-down launcher:
    /Volumes/TB5/pleias-ocr/py.sh /Volumes/TB5/pleias-ocr/tools/convert_coreml.py [--precision fp32|fp16] [models...]
    ... convert_coreml.py --validate [--precision ...] [--units cpu|gpu|all] [models...]   # coremltools predict vs fixtures

Outputs: /Volumes/TB5/pleias-ocr/coreml/<precision>/<model>.mlpackage, coreml/models.json (I/O spec),
coreml/<precision>/convert_log.json, coreml/<precision>/validate_<units>.json.
See coreml_wrappers.py for the exact contract (int32 I/O, math decoder dummy cache slot).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import coremltools as ct
from coremltools.proto import FeatureTypes_pb2 as ft
from coreml_wrappers import WRAPPERS
from coreml_fixtures import iter_calls, load_io, to_model_inputs, from_model_outputs, compare

OUT = "/Volumes/TB5/pleias-ocr/coreml"
F32, I32 = np.float32, np.int32
R = ct.RangeDim

# Flexible shapes (RangeDim). Bounds: from the reference pipeline's own caps (see REPORT.md).
#   name -> (inputs: [(name, shape-with-RangeDims, example shape, dtype)], output names)
B_REC = R(1, 256, 8)


def specs():
    return {
        "det": ([("x", (R(1, 4, 1), 1, R(32, 4096, 1024), R(32, 4096, 768)), (1, 1, 1024, 768), F32)],
                ["seg", "dist", "reg"]),
        "orient2_page": ([("x", (1, 1, 512, 512), (1, 1, 512, 512), F32)], ["logits"]),
        "orient2_line": ([("x", (R(1, 1024, 8), 1, 32, R(16, 8192, 384)), (8, 1, 32, 384), F32),
                          ("w", (R(1, 1024, 8),), (8,), I32)], ["logits"]),
        "route_v2_enc": ([("x", (R(1, 4096, 8), 1, 32, R(32, 1024, 512)), (8, 1, 32, 512), F32),
                          ("widths", (R(1, 4096, 8),), (8,), I32)], ["emb"]),
        "route_v2_page": ([("emb", (R(1, 8192, 64), 128), (64, 128), F32),
                           ("geo", (R(1, 8192, 64), 8), (64, 8), F32)], ["script", "ink", "math", "hw_page"]),
        **{k: ([("x", (B_REC, 1, 64, R(4, 8192, 800)), (8, 1, 64, 800), F32), ("w", (B_REC,), (8,), I32)],
               ["lg", "ln", "ink", "emb"]) for k in ("rec_base", "rec_cjk", "rec_rtl", "rec_world", "rec_hw_latin")},
        "linenet_v4": ([("x", (1, 1, R(32, 4096, 1056), R(32, 4096, 1600)), (1, 1, 1056, 1600), F32)], ["core"]),
        "math1d_v2_enc": ([("x", (B_REC, 1, 96, R(8, 2048, 1216)), (8, 1, 96, 1216), F32), ("w", (B_REC,), (8,), I32)],
                          ["ck", "cv", "cmask"]),
        "math1d_v2_dec_step_kv": ([
            ("tok", (B_REC,), (8,), I32),
            ("pos_t", (1,), (1,), I32),
            ("sk", (3, B_REC, 8, R(1, 1024, 5), 24), (3, 8, 8, 5, 24), F32),
            ("sv", (3, B_REC, 8, R(1, 1024, 5), 24), (3, 8, 8, 5, 24), F32),
            ("ck", (3, B_REC, 8, R(1, 1024, 152), 24), (3, 8, 8, 152, 24), F32),
            ("cv", (3, B_REC, 8, R(1, 1024, 152), 24), (3, 8, 8, 152, 24), F32),
            ("cmask", (B_REC, 1, 1, R(1, 1024, 152)), (8, 1, 1, 152), F32)], ["logits", "nsk", "nsv"]),
        "rel2": ([("f", (1, R(1, 4096, 64), 34), (1, 64, 34), F32), ("ge", (1, R(1, 4096, 64), 192), (1, 64, 192), F32),
                  ("rec_emb", (1, R(1, 4096, 64), 192), (1, 64, 192), F32), ("has_emb", (1, R(1, 4096, 64)), (1, 64), F32)],
                 ["succ", "start", "same", "cell", "cls", "row", "col", "before", "cspan", "rspan"]),
    }


def example_inputs(name, ins):
    rng = np.random.default_rng(0)
    xs = []
    for (n, _, ex, dt) in ins:
        if dt == I32:
            if n in ("w", "widths"):
                a = np.full(ex, 400, np.int32)
            elif n == "pos_t":
                a = np.array([4], np.int32)
            else:
                a = rng.integers(0, 2000, ex).astype(np.int32)
            xs.append(torch.from_numpy(a))
        else:
            a = rng.random(ex, dtype=np.float32)
            if n == "cmask":
                a = np.zeros(ex, np.float32)
            xs.append(torch.from_numpy(a))
    return xs


def _range_json(d):
    if isinstance(d, ct.RangeDim):
        return {"min": d.lower_bound, "max": d.upper_bound}
    return d


def convert(name, precision):
    ins, outs = specs()[name]
    net = WRAPPERS[name]().eval()
    ex = example_inputs(name, ins)
    with torch.inference_mode():
        traced = torch.jit.trace(net, tuple(ex), check_trace=False)
    t0 = time.time()
    mlm = ct.convert(
        traced,
        inputs=[ct.TensorType(name=n, shape=ct.Shape(shape=s), dtype=dt) for (n, s, _, dt) in ins],
        outputs=[ct.TensorType(name=o) for o in outs],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT32 if precision == "fp32" else ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    mlm.short_description = f"Pleias-OCR {name} ({precision}); I/O contract: coreml/models.json"
    mlm.version = "1b64b7684b082493708657aab7dd6fb39103ef70"
    path = os.path.join(OUT, precision, f"{name}.mlpackage")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mlm.save(path)
    spec = mlm.get_spec()
    io = {
        "inputs": [{"name": n, "shape": [_range_json(d) for d in s], "dtype": "int32" if dt == I32 else "float32",
                    "onnx_dtype": "int64" if dt == I32 else "float32"} for (n, s, _, dt) in ins],
        "outputs": [{"name": o.name,
                     "dtype": ft.ArrayFeatureType.ArrayDataType.Name(o.type.multiArrayType.dataType).lower(),
                     "onnx_dtype": "int64" if o.type.multiArrayType.dataType == ft.ArrayFeatureType.INT32 else "float32"}
                    for o in spec.description.output],
    }
    return path, io, time.time() - t0


def validate(name, precision, units, max_calls):
    cu = {"cpu": ct.ComputeUnit.CPU_ONLY, "gpu": ct.ComputeUnit.CPU_AND_GPU, "all": ct.ComputeUnit.ALL,
          "ne": ct.ComputeUnit.CPU_AND_NE}[units]
    mlm = ct.models.MLModel(os.path.join(OUT, precision, f"{name}.mlpackage"), compute_units=cu)
    in_names = [i.name for i in mlm.get_spec().description.input]
    out_names = [o.name for o in mlm.get_spec().description.output]
    worst, n, dt = {}, 0, 0.0
    for page, k, c, d in iter_calls(name, per_page_max=max_calls):
        ins, want = load_io(c, d)
        feed = dict(zip(in_names, to_model_inputs(name, ins)))
        t0 = time.perf_counter()
        res = mlm.predict(feed)
        dt += time.perf_counter() - t0
        got = from_model_outputs(name, [res[o] for o in out_names])
        for j, r in enumerate(compare(name, got, want)):
            w = worst.setdefault(c["output_names"][j], {})
            for kk, v in r.items():
                w[kk] = (w.get(kk, True) and v) if isinstance(v, bool) else max(w.get(kk, v), v)
        n += 1
    return {"calls": n, "predict_s": round(dt, 3), "worst": worst}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--units", default="cpu", choices=["cpu", "gpu", "all", "ne"])
    ap.add_argument("--max-calls", type=int, default=3, help="per page and model")
    a = ap.parse_args()
    torch.set_num_threads(4)
    names = a.models or list(WRAPPERS)
    os.makedirs(os.path.join(OUT, a.precision), exist_ok=True)
    if a.validate:
        logp = os.path.join(OUT, a.precision, f"validate_{a.units}.json")
        log = json.load(open(logp)) if os.path.exists(logp) else {}
        for nm in names:
            log[nm] = validate(nm, a.precision, a.units, a.max_calls)
            print(nm, json.dumps(log[nm]), flush=True)
            json.dump(log, open(logp, "w"), indent=1)
        return
    specp = os.path.join(OUT, "models.json")
    allspec = json.load(open(specp)) if os.path.exists(specp) else {}
    logp = os.path.join(OUT, a.precision, "convert_log.json")
    log = json.load(open(logp)) if os.path.exists(logp) else {}
    for nm in names:
        path, io, secs = convert(nm, a.precision)
        allspec[nm] = io
        log[nm] = {"path": path, "convert_s": round(secs, 1)}
        print(nm, "->", path, f"{secs:.1f}s", flush=True)
        json.dump(allspec, open(specp, "w"), indent=1)
        json.dump(log, open(logp, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
