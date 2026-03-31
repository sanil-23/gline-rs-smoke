# gline-rs-smoke

Rust smoke harness for running a GLiNER relex ONNX bundle and decoding both entities and relations.

This is the TinyHumans-side proof harness for:
- loading an exported `gliner-relex` ONNX model
- building the joint `<<ENT>>` + `<<REL>>` prompt
- decoding entity spans
- decoding `rel_idx` / `rel_logits` / `rel_mask` directly

It does not rely on the stock `gline-rs` relation pipeline, because the exported relex model uses a different output shape than the token-mode relation helper.

## Inputs

The model directory must contain:
- `model.onnx`
- `tokenizer.json`
- `gliner_config.json`

## Usage

```powershell
cargo run --release -- `
  --model-dir C:\path\to\gliner-relex-large-v0.5-onnx `
  --text "Bill Gates co-founded Microsoft in 1975." `
  --entity-label person `
  --entity-label company `
  --relation-label co-founded `
  --relation-label founded
```

JSON output:

```powershell
cargo run --release -- `
  --model-dir C:\path\to\gliner-relex-large-v0.5-onnx `
  --text "Bill Gates co-founded Microsoft in 1975." `
  --entity-label person `
  --entity-label company `
  --relation-label co-founded `
  --relation-label founded `
  --json
```

You can also set:
- `GLINER_RELEX_MODEL_DIR`
- `ORT_DYLIB_PATH`
- `ORT_LIB_LOCATION`

On Windows, the binary will try to discover `onnxruntime.dll` from the local UV cache if `ORT_DYLIB_PATH` is not already set.

## Notes

- This repo is meant to stay small and reproducible.
- The ONNX model bundle should live outside the repo.
- The upstream GLiNER exporter needed a small GCN normalization patch for the relex model to export cleanly to ONNX.
