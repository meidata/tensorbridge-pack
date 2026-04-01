/**
 * Remap a PyTorch state dict key to TensorBridge format.
 *
 * PyTorch uses dotted paths like "encoder.layer.0.attention.self.query.weight"
 * TensorBridge uses a simplified naming convention:
 *   - "Linear.weight" -> "linear.w"
 *   - "Linear.bias"   -> "linear.b"
 *   - "Embedding.weight" -> "embed.w"
 *
 * Returns the remapped key, or the original key if no mapping applies.
 */

interface KeyMapping {
  pattern: RegExp;
  replace: string;
}

// BUG (Mission 1): The Linear pattern uses an escaped dot `\\.` which matches
// a literal backslash followed by any character, instead of matching a literal dot.
// The fix is to use `\.` (escaped dot in regex = literal dot).
const KEY_MAPPINGS: KeyMapping[] = [
  // Linear layers
  { pattern: /Linear\\.weight/g, replace: "linear.w" },
  { pattern: /Linear\\.bias/g, replace: "linear.b" },
  // Embedding layers
  { pattern: /Embedding\.weight/g, replace: "embed.w" },
  // Dropout (strip from key path — no-op in inference)
  { pattern: /\.Dropout/g, replace: "" },
];

// TODO (Mission 2): Add LayerNorm mappings
// PyTorch: layernorm.weight / layernorm.bias
// TensorBridge: ln.gamma / ln.beta

export function convertKey(pytorchKey: string): string {
  let result = pytorchKey;

  for (const mapping of KEY_MAPPINGS) {
    result = result.replace(mapping.pattern, mapping.replace);
  }

  return result;
}

/**
 * Convert all keys in a state dict.
 */
export function convertAllKeys(
  keys: string[]
): { sourceKey: string; targetKey: string }[] {
  return keys.map((key) => ({
    sourceKey: key,
    targetKey: convertKey(key),
  }));
}
