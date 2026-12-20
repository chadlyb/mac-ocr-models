# Docbucket embedding model

`granite_embed.mlpackage`: IBM's granite-embedding-97m-multilingual-r2 (Apache-2.0, see LICENSE), commit
d0638e6c9b1f30388df3fd3187951b547c422883, converted to a Core ML mlprogram (FP16 weights and compute, enumerated
shapes batch 1|8 x length 32|64|128|256|512) by Docbucket's tooling (`tools/convert_coreml.py` in the conversion
folder). Inputs `input_ids`, `attention_mask` int32 [B,T]; output `embedding` float32 [B,384] = CLS of the final
norm, L2-normalised. `tokenizer.json` is IBM's file from the same commit, byte for byte. Provenance, signature check
and parity numbers: Docbucket `docs/EMBEDDING-MODEL.md`.
