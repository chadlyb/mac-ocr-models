"""Thin torch wrappers that reproduce the exact I/O contract of the reference ONNX graphs, in a form that
converts cleanly to Core ML with flexible shapes.

The only network code used is the reviewed `torch/models.py` of the pinned bundle (loaded from its file path,
no other remote code). Weights are loaded with `safetensors` only.

Contract differences vs ONNX (bridged by the Swift `CoreMLBackend`):
  * int64 inputs/outputs become int32 (Core ML has no int64 model I/O).
  * math1d_v2_dec_step_kv: `sk`/`sv` inputs carry one extra leading *dummy* slot on the P axis
    ([3,B,8,P+1,24], slot 0 ignored via an additive -3e4 bias), so the first step (P=0) never needs a
    zero-sized tensor. Outputs `nsk`/`nsv` also keep that slot: [3,B,8,P+2,24]; the backend drops slot 0 to
    return ONNX's [3,B,8,P+1,24]. (Returning k[:, :, 1:] from the model hit a Core ML runtime bug on macOS
    27 / coremltools 9: stack(slice(concat)) outputs came back with wrong contents on CPU and GPU, while
    the same program in MIL was correct. Emitting the un-sliced concat avoids it.)
Everything else (names, order, shapes, float semantics) is identical to the ONNX graphs.

Rewrites (numerically identical in exact arithmetic):
  * size-based F.interpolate in det/linenet → scale_factor=2 (valid because callers pad H,W to multiples of 32).
  * nn.TransformerEncoderLayer / key_padding_mask → explicit pre-LN attention with an additive -3e4 mask
    (no -inf, no 0*inf, FP16-safe; exp(-3e4) underflows to exactly 0 in FP32 like ONNX's -inf mask).
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

BUNDLE = Path("/Volumes/TB5/pleias-ocr/models/1b64b7684b082493708657aab7dd6fb39103ef70")
TORCH_DIR = BUNDLE / "torch"
MASK_NEG = -3.0e4


def load_models_module():
    spec = importlib.util.spec_from_file_location("pleias_torch_models", TORCH_DIR / "models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = load_models_module()
MANIFEST = json.loads((TORCH_DIR / "manifest.json").read_text())


def _load(cls, kw, key):
    m = cls(**kw)
    m.load_state_dict(load_file(str(TORCH_DIR / MANIFEST["models"][key]), device="cpu"), strict=True)
    return m.eval()


def _attn(x, in_w, in_b, out_proj, heads, bias):
    """Multi-head self-attention (nn.MultiheadAttention math) with an additive bias [B,1,1,L] or [B,h,L,L]."""
    # reshape(B, -1, <static>): only one traced dim. (unflatten lowers to a concat with an empty shape
    # slice, which MPSGraph rejects on GPU: "'mps.concat' op failed to infer returned types".)
    D = out_proj.in_features  # python ints (static), not traced shapes
    hd = D // heads
    B = x.shape[0]
    qkv = F.linear(x, in_w, in_b).reshape(B, -1, 3, heads, hd)
    q = qkv[:, :, 0].transpose(1, 2)
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)
    att = torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5)
    if bias is not None:
        att = att + bias
    att = torch.softmax(att, dim=-1)
    return out_proj(torch.matmul(att, v).transpose(1, 2).reshape(B, -1, D))


def _enc_layer(ly: nn.TransformerEncoderLayer, x, bias, act=F.relu):
    """Pre-LN (norm_first=True) TransformerEncoderLayer, eval mode."""
    x = x + _attn(ly.norm1(x), ly.self_attn.in_proj_weight, ly.self_attn.in_proj_bias, ly.self_attn.out_proj,
                  ly.self_attn.num_heads, bias)
    return x + ly.linear2(act(ly.linear1(ly.norm2(x))))


def _lens_mask(widths, add, div, T):
    """lens = clamp((w + add) // div, 1, T) and the [B, T] float frame mask, using int32 ops only.

    coremltools lowers torch floor-division by casting to float, which an FP16 build turns into fp16
    arithmetic (wrong above 2048, e.g. wide rec lines up to w=8192). Instead: frame t is valid iff
    (t + 1) * div <= w + add; lens = number of valid frames (= clamp(.., 0, T)), then max(lens, 1).
    All of this stays int32 in MIL, so `ln` is an exact int32 output in every precision."""
    idx = torch.arange(T, dtype=torch.int32)
    valid = ((idx + 1) * div)[None] <= (widths + add)[:, None]
    lens = valid.to(torch.int32).sum(1, dtype=torch.int32)
    lens = lens + (lens < 1).to(torch.int32)
    m = (idx[None] < lens[:, None]).float()
    return lens, m


# --------------------------------------------------------------------------- det
class DetW(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = _load(M.DetFast, MANIFEST["arch"]["det"], "det")

    def forward(self, x):
        d = self.m
        fs = [d.stem(x)]
        for st in d.st:
            fs.append(st(fs[-1]))
        y = d.lat[-1](fs[-1])
        for f, l in zip(reversed(fs[1:-1]), reversed(d.lat[:-1])):
            y = l(f) + F.interpolate(y, scale_factor=2.0, mode="nearest")
        o = d.head(d.lat_p2(fs[0]) + F.interpolate(d.up_p2(y), scale_factor=2.0, mode="nearest"))
        return o[:, :1], F.softplus(o[:, 1:]) * 8.0, d.reg(y)


# --------------------------------------------------------------------------- orientation
class OrientPageW(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = _load(M.OrientCNN, MANIFEST["arch"]["orient2_page"], "orient2_page")

    def forward(self, x):
        return self.m(x)


class OrientLineW(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = _load(M.OrientCNN, MANIFEST["arch"]["orient2_line"], "orient2_line")

    def forward(self, x, w):
        y = self.m.f(x)
        T = y.shape[-1]
        stride = 2 ** (len(self.m.f) // 6)
        _, m = _lens_mask(w, stride - 1, stride, T)
        m = m[:, None, None, :]
        pooled = (y * m).sum(dim=(2, 3)) / (m.sum(dim=(2, 3)) * y.shape[2]).clamp(min=1.0)
        return self.m.h(pooled).squeeze(-1)


# --------------------------------------------------------------------------- router
class RouteEncW(nn.Module):
    def __init__(self):
        super().__init__()
        r = _load(M.RouteV2, MANIFEST["arch"]["route_v2"], "route_v2")
        self.m = r.enc

    def forward(self, x, widths):
        e = self.m
        h = F.avg_pool2d(x, 2)
        for conv, bn in zip(e.convs, e.bns):
            h = F.max_pool2d(F.relu(bn(conv(h))), 2)
        h = h.mean(dim=2)
        T = h.shape[-1]
        _, m = _lens_mask(widths, 0, 32, T)
        m = m[:, None, :]
        h_mean = (h * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
        h_max = (h - (1.0 - m) * 1e4).max(dim=-1).values
        return e.ln(e.proj(torch.cat([h_mean, h_max], dim=-1)))


class RoutePageW(nn.Module):
    def __init__(self):
        super().__init__()
        r = _load(M.RouteV2, MANIFEST["arch"]["route_v2"], "route_v2")
        self.m = r.page

    def forward(self, emb, geo):
        return self.m(emb, geo)


# --------------------------------------------------------------------------- recognizers
class RecW(nn.Module):
    def __init__(self, key):
        super().__init__()
        self.m = _load(M.RecFast, MANIFEST["arch"][key], key)

    def forward(self, x, w):
        r = self.m
        f = r.stem(x)
        B, C, H, T = f.shape
        f = r.proj(f.reshape(x.shape[0], r.proj[0].in_channels, -1))  # [B, C*H, T], one traced dim
        lens, m = _lens_mask(w, 3, 4, T)
        for b in r.blocks:
            f = b(f, m[:, None])
        f = r.norm(f.transpose(1, 2))
        emb = (f * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        return r.head(f), lens, r.ink(emb), r.emb_proj(emb)


class HWRecW(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = _load(M.HWRecognizer, MANIFEST["arch"]["rec_hw_latin"], "rec_hw_latin")

    def forward(self, x, w):
        r = self.m
        f = r.s2d(r.stem(x))
        B, C, H, T = f.shape
        f = r.proj(f.reshape(x.shape[0], r.proj.in_channels, -1))
        lens, m = _lens_mask(w, 3, 4, T)
        for blk in r.blocks:
            f = blk(f, m[:, None])
        h = f.transpose(1, 2)
        bias = ((1.0 - m) * MASK_NEG)[:, None, None, :]
        for ly in r.attn:
            h = _enc_layer(ly, h, bias)
        h = r.norm(h)
        emb = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        return r.ctc(h), lens, r.ink(emb), emb


class LineNetW(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = _load(M.LineNet, MANIFEST["arch"]["linenet"], "linenet")
        assert self.m.lvl == 0

    def forward(self, x):
        n = self.m
        fs = []
        for e in n.enc:
            x = e(x)
            fs.append(x)
        y = n.lat[-1](fs[-1])
        for i in range(len(fs) - 2, n.lvl - 1, -1):
            y = n.dec[i](F.interpolate(y, scale_factor=2.0, mode="bilinear", align_corners=False) + n.lat[i](fs[i]))
        return n.head(y)


# --------------------------------------------------------------------------- math
def _math_module():
    mcfg = json.loads((TORCH_DIR / MANIFEST["configs"]["math_config"]).read_text())
    kw = {k: mcfg[k] for k in ("nvoc", "d", "blocks", "enc_layers", "dec_layers", "heads", "ffn", "max_len", "H") if k in mcfg}
    return _load(M.Math1DV2, kw, "math1d_v2")


class MathEncW(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = _math_module()

    def forward(self, x, w):
        mm = self.m
        f = mm.s3(mm.s2(mm.s1(x)))
        f = F.hardswish(f + mm.r2d(f))
        f = mm.bands(f)
        B, C, Hb, T = f.shape
        f = mm.band_proj(f.reshape(x.shape[0], mm.band_proj[0].in_channels, -1))
        _, vf = _lens_mask(w, 7, 8, T)
        for blk in mm.blocks:
            f = blk(f, vf[:, None])
        f = f.transpose(1, 2) + mm.enc_pe[:T].unsqueeze(0)
        bias = ((1.0 - vf) * MASK_NEG)[:, None, None, :]
        for ly in mm.enc:
            f = _enc_layer(ly, f, bias)
        mem = mm.enc_norm(f)
        nh, hd = mm.heads, mm.d // mm.heads
        ck_l, cv_l = [], []
        for ly in mm.dec:
            w_kv = ly.multihead_attn.in_proj_weight[mm.d:]
            b_kv = ly.multihead_attn.in_proj_bias[mm.d:]
            kv = F.linear(mem, w_kv, b_kv).reshape(B, T, 2, nh, hd)
            ck_l.append(kv[:, :, 0].transpose(1, 2))
            cv_l.append(kv[:, :, 1].transpose(1, 2))
        # ONNX: cmask = pad_mask * -1e9, shape [B,1,1,T]. `where` (not a multiply) so an FP16 build yields
        # 0 / -inf instead of 0*inf = NaN; the decoder clamps it to -3e4.
        cmask = torch.where(vf > 0.5, torch.zeros_like(vf), torch.full_like(vf, -1.0e9))[:, None, None, :]
        return torch.stack(ck_l, 0), torch.stack(cv_l, 0), cmask


class MathDecW(nn.Module):
    """decode_step with a dummy slot 0 on the self-attention cache (see module docstring)."""

    def __init__(self):
        super().__init__()
        self.m = _math_module()

    def forward(self, tok, pos_t, sk, sv, ck, cv, cmask):
        mm = self.m
        B = tok.shape[0]
        nh, hd = mm.heads, mm.d // mm.heads
        scale = hd ** -0.5
        h = (mm.tok_emb(tok) + mm.pos_emb(pos_t)).unsqueeze(1)
        Lk = sk.shape[3] + 1
        dbias = (torch.arange(Lk) == 0).float() * MASK_NEG  # masks the dummy slot
        # cmask is 0 / -1e9; clamp keeps it FP16-finite (exp(-3e4) == exp(-1e9) == 0 in FP32 too).
        cbias = cmask.clamp(min=MASK_NEG)
        nsk, nsv = [], []
        for li, ly in enumerate(mm.dec):
            u = ly.norm1(h)
            qkv = F.linear(u, ly.self_attn.in_proj_weight, ly.self_attn.in_proj_bias).reshape(B, 1, 3, nh, hd)
            q = qkv[:, :, 0].transpose(1, 2)
            k = torch.cat([sk[li], qkv[:, :, 1].transpose(1, 2)], dim=2)
            v = torch.cat([sv[li], qkv[:, :, 2].transpose(1, 2)], dim=2)
            nsk.append(k)  # dummy slot 0 kept (see module docstring)
            nsv.append(v)
            att = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale + dbias, dim=-1)
            ctx = torch.matmul(att, v).transpose(1, 2).reshape(B, 1, mm.d)
            h = h + ly.self_attn.out_proj(ctx)
            u2 = ly.norm2(h)
            q2 = F.linear(u2, ly.multihead_attn.in_proj_weight[:mm.d], ly.multihead_attn.in_proj_bias[:mm.d])
            q2 = q2.reshape(B, 1, nh, hd).transpose(1, 2)
            att2 = torch.softmax(torch.matmul(q2, ck[li].transpose(-2, -1)) * scale + cbias, dim=-1)
            ctx2 = torch.matmul(att2, cv[li]).transpose(1, 2).reshape(B, 1, mm.d)
            h = h + ly.multihead_attn.out_proj(ctx2)
            h = h + ly.linear2(F.relu(ly.linear1(ly.norm3(h))))
        lg = mm.head(mm.dec_norm(h[:, 0]))
        return lg, torch.stack(nsk, 0), torch.stack(nsv, 0)


# --------------------------------------------------------------------------- layout
class Rel2W(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = _load(M.RelV2Geo, MANIFEST["arch"]["rel2"], "rel2")

    def forward(self, f, ge, rec_emb, has_emb):
        # = RelV2Geo.forward_single with view(B, N, ...) / reshape(B, N, d) replaced by reshape(1, -1, ...).
        r = self.m
        x = r.f(f) + ge + r.rec_proj(rec_emb) * has_emb.unsqueeze(-1)
        pg = M._pair_geo_feats(f)
        ab = r.pair_attn(pg).permute(0, 3, 1, 2)
        hd = r.d // r.heads
        ascale = hd ** -0.5
        for li, ly in enumerate(r.tf.layers):
            h = ly.norm1(x)
            qkv = F.linear(h, ly.self_attn.in_proj_weight, ly.self_attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(1, -1, r.heads, hd).transpose(1, 2)  # B == 1 (rel2 contract)
            k = k.reshape(1, -1, r.heads, hd).transpose(1, 2)
            v = v.reshape(1, -1, r.heads, hd).transpose(1, 2)
            att = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * ascale + ab[:, li * r.heads:(li + 1) * r.heads], dim=-1)
            ctx = torch.matmul(att, v).transpose(1, 2).reshape(1, -1, r.d)
            x = x + ly.self_attn.out_proj(ctx)
            x = x + ly.linear2(F.gelu(ly.linear1(ly.norm2(x))))
        x = r.ln(x)
        sc = r.d ** -0.5
        po = r.pair_out(pg)
        succ = torch.cat([r.q(x) @ r.k(x).transpose(1, 2) * sc + po[..., 0], r.end(x)], -1)
        same = r.sa(x) @ r.sb(x).transpose(1, 2) * sc + po[..., 1]
        cell = r.ca(x) @ r.cb(x).transpose(1, 2) * sc + po[..., 2]
        row = r.ra(x) @ r.rb(x).transpose(1, 2) * sc + po[..., 3]
        col = r.ka(x) @ r.kb(x).transpose(1, 2) * sc + po[..., 4]
        ba_x, bb_x = r.ba(x), r.bb(x)
        p_bf = po[..., 5]
        before = (ba_x @ bb_x.transpose(1, 2) - bb_x @ ba_x.transpose(1, 2)) * sc + (p_bf - p_bf.transpose(1, 2))
        return succ, r.start(x)[..., 0], same, cell, r.cls(x), row, col, before, r.cspan(x), r.rspan(x)


WRAPPERS = {
    "det": DetW,
    "orient2_page": OrientPageW,
    "orient2_line": OrientLineW,
    "route_v2_enc": RouteEncW,
    "route_v2_page": RoutePageW,
    "rec_base": lambda: RecW("rec_base"),
    "rec_cjk": lambda: RecW("rec_cjk"),
    "rec_rtl": lambda: RecW("rec_rtl"),
    "rec_world": lambda: RecW("rec_world"),
    "rec_hw_latin": HWRecW,
    "linenet_v4": LineNetW,
    "math1d_v2_enc": MathEncW,
    "math1d_v2_dec_step_kv": MathDecW,
    "rel2": Rel2W,
}
