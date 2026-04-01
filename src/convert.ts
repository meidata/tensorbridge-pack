import type { StateDict, ConversionResult, ConvertedEntry } from "./types.js";
import { convertKey } from "./convert-key.js";
import { validateShapes } from "./validate-shapes.js";
import { splitQKV } from "./split-qkv.js";

/**
 * Convert a PyTorch state dict to TensorBridge format.
 *
 * Pipeline:
 * 1. Remap all keys using convertKey()
 * 2. Split QKV attention tensors using splitQKV()
 * 3. Validate shapes using validateShapes()
 * 4. Return the converted entries and any errors
 */
export function convert(source: StateDict): ConversionResult {
  const errors: string[] = [];

  // Step 1: Convert keys
  const entries = Object.entries(source).map(([key, meta]) => ({
    key: convertKey(key),
    meta,
  }));

  // Step 2: Split QKV tensors
  const { converted: splitEntries, errors: splitErrors } = splitQKV(entries);
  errors.push(...splitErrors);

  // Step 3: Build converted entries with target metadata
  const converted: ConvertedEntry[] = splitEntries.map((entry) => ({
    ...entry,
  }));

  // Step 4: Validate shapes
  const shapePairs = converted.map((e) => ({
    key: e.targetKey,
    source: e.sourceMeta,
    target: e.targetMeta,
  }));
  const shapeErrors = validateShapes(shapePairs);
  for (const se of shapeErrors) {
    errors.push(
      `Shape mismatch for "${se.key}": source ${JSON.stringify(se.sourceShape)} ` +
        `(${se.sourceElements} elements) vs target ${JSON.stringify(se.targetShape)} ` +
        `(${se.targetElements} elements)`
    );
  }

  return { entries: converted, errors };
}
