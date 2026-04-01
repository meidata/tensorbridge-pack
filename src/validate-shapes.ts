import type { TensorMeta, ShapeError } from "./types.js";

/**
 * Validate that source and target tensors have compatible shapes.
 *
 * Two tensors are "compatible" if they have the same total number of elements
 * (i.e., the product of their dimensions is equal).
 *
 * Examples:
 *   [768, 768] vs [768, 768] -> compatible (589,824 == 589,824)
 *   [3, 4] vs [12] -> compatible (12 == 12)
 *   [768, 768] vs [512, 512] -> NOT compatible (589,824 != 262,144)
 *   [] vs [] -> compatible (scalar, 1 == 1)
 *
 * TODO (Mission 3): Implement this function.
 * Return an array of ShapeError objects for each incompatible pair.
 * An empty array means all shapes are compatible.
 */
export function validateShapes(
  _pairs: { key: string; source: TensorMeta; target: TensorMeta }[]
): ShapeError[] {
  // Stub: return empty (no validation)
  return [];
}
