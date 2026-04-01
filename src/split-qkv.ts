import type { TensorMeta, ConvertedEntry } from "./types.js";

/**
 * Split concatenated QKV attention tensors into separate Q, K, V entries.
 *
 * PyTorch stores Q, K, V as a single tensor:
 *   "attn.qkv.weight" with shape [3 * hidden_dim, hidden_dim]
 *   "attn.qkv.bias"   with shape [3 * hidden_dim]
 *
 * TensorBridge needs three separate tensors:
 *   "attn.q.weight" [hidden_dim, hidden_dim]
 *   "attn.k.weight" [hidden_dim, hidden_dim]
 *   "attn.v.weight" [hidden_dim, hidden_dim]
 *   (and similarly for bias: [hidden_dim] each)
 *
 * Rules:
 * - Only split keys that contain ".qkv." in the name
 * - The first dimension of weight tensors must be divisible by 3
 * - For bias tensors (1-D), the single dimension must be divisible by 3
 * - If not divisible by 3, return an error string (don't throw)
 * - Non-QKV keys should pass through unchanged
 *
 * TODO (Mission 4): Implement this function.
 */
export function splitQKV(
  _entries: { key: string; meta: TensorMeta }[]
): { converted: ConvertedEntry[]; errors: string[] } {
  // Stub: pass through all entries unchanged
  return {
    converted: _entries.map((e) => ({
      sourceKey: e.key,
      targetKey: e.key,
      sourceMeta: e.meta,
      targetMeta: e.meta,
    })),
    errors: [],
  };
}
