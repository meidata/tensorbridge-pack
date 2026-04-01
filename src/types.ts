/**
 * Metadata for a single tensor in a model state dict.
 */
export interface TensorMeta {
  /** Shape dimensions, e.g. [768, 768] for a weight matrix */
  shape: number[];
  /** Data type, e.g. "float32", "float16" */
  dtype: string;
}

/**
 * A state dict maps layer-qualified tensor names to their metadata.
 * Example: { "encoder.layer.0.attention.self.query.weight": { shape: [768, 768], dtype: "float32" } }
 */
export type StateDict = Record<string, TensorMeta>;

/**
 * Result of converting a single tensor entry.
 */
export interface ConvertedEntry {
  sourceKey: string;
  targetKey: string;
  sourceMeta: TensorMeta;
  targetMeta: TensorMeta;
}

/**
 * Shape validation error for a single tensor pair.
 */
export interface ShapeError {
  key: string;
  sourceShape: number[];
  targetShape: number[];
  sourceElements: number;
  targetElements: number;
}

/**
 * Result of a full checkpoint conversion.
 */
export interface ConversionResult {
  entries: ConvertedEntry[];
  errors: string[];
}
