# TensorBridge

Welcome to TensorBridge! We help ML teams deploy PyTorch models to production inference engines.

## What This Project Does

TensorBridge converts PyTorch model checkpoint files into our optimized format. The converter reads a "state dict" (a mapping of layer names to tensor metadata) and:

1. **Remaps keys** from PyTorch naming conventions to TensorBridge format
2. **Validates shapes** to catch dimension mismatches before they cause runtime errors
3. **Splits attention tensors** (QKV) from PyTorch's concatenated format to separate Q, K, V tensors
4. **Writes output** in TensorBridge's `.tb.json` format

## Project Structure

```
src/
  types.ts            - Type definitions (StateDict, TensorMeta, etc.)
  convert-key.ts      - Key remapping logic (PyTorch -> TensorBridge naming)
  validate-shapes.ts  - Shape compatibility validation (stub)
  split-qkv.ts        - QKV attention tensor splitting (stub)
  convert.ts          - Main conversion pipeline
  cli.ts              - CLI entry point (stub)
fixtures/
  simple-model.json       - Small model state dict for testing
  attention-model.json    - Model with QKV attention layers
  large-model-manifest.ndjson - NDJSON manifest for streaming tests
tests/
  mission-N.test.ts   - Tests for each mission
```

## Quick Start

```bash
npm install          # Install dependencies
npm test             # Run all tests
npm run test:mission-1  # Run tests for mission 1
```

## What's a State Dict?

A state dict is just a key-value map. Keys are dot-separated paths like `encoder.layer.0.Linear.weight`, and values are tensor metadata (shape and data type). Think of it as a JSON object describing the structure of a neural network's parameters.

You don't need to know anything about machine learning to work on this project. It's pure data transformation: read keys, remap them, validate shapes, write output.

## Current Status

The converter works for simple models but has a known bug in the key remapping logic (CI is red). A customer also reported that attention layer conversions produce garbage output — that's the QKV splitting issue.
