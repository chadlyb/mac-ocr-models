# Docbucket embedding model (8-bit weights)

`granite_embed.mlpackage`: IBM's granite-embedding-97m-multilingual-r2 (Apache-2.0, see LICENSE), commit
d0638e6c9b1f30388df3fd3187951b547c422883, converted to a Core ML mlprogram by Docbucket's tooling
(`tools/convert_coreml.py`, FP16), then every weight (the 180,000 x 384 token-embedding table included) quantised to
int8, per-channel symmetric (`tools/quantize_coreml.py`, coremltools `linear_quantize_weights`); compute stays FP16.
Enumerated shapes batch 1|8 x length 32|64|128|256|512. Inputs `input_ids`, `attention_mask` int32 [B,T]; output
`embedding` float32 [B,384] = CLS of the final norm, L2-normalised. `tokenizer.json` is IBM's file from the same
commit, byte for byte. Vectors differ from the FP16 model's (manifest id `granite-97m-r2-int8-v1`), so a semantic
index made with the other model is rebuilt. Provenance, parity and evaluation: Docbucket `docs/EMBEDDING-MODEL.md`.
