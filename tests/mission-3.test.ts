import { describe, it, expect } from "vitest";
import { validateShapes } from "../src/validate-shapes.js";

describe("Mission 3: Shape Validation", () => {
  it("returns empty array for compatible shapes", () => {
    const errors = validateShapes([
      {
        key: "layer.0.weight",
        source: { shape: [768, 768], dtype: "float32" },
        target: { shape: [768, 768], dtype: "float32" },
      },
    ]);
    expect(errors).toEqual([]);
  });

  it("detects incompatible shapes", () => {
    const errors = validateShapes([
      {
        key: "layer.0.weight",
        source: { shape: [768, 768], dtype: "float32" },
        target: { shape: [512, 512], dtype: "float32" },
      },
    ]);
    expect(errors).toHaveLength(1);
    expect(errors[0].key).toBe("layer.0.weight");
    expect(errors[0].sourceElements).toBe(768 * 768);
    expect(errors[0].targetElements).toBe(512 * 512);
  });

  it("treats reshaping as compatible (same element count)", () => {
    const errors = validateShapes([
      {
        key: "layer.0.weight",
        source: { shape: [3, 4], dtype: "float32" },
        target: { shape: [12], dtype: "float32" },
      },
    ]);
    expect(errors).toEqual([]);
  });

  it("handles scalar tensors (empty shape)", () => {
    const errors = validateShapes([
      {
        key: "scale",
        source: { shape: [], dtype: "float32" },
        target: { shape: [], dtype: "float32" },
      },
    ]);
    expect(errors).toEqual([]);
  });

  it("handles 1-D vs 2-D with same element count", () => {
    const errors = validateShapes([
      {
        key: "bias",
        source: { shape: [768], dtype: "float32" },
        target: { shape: [1, 768], dtype: "float32" },
      },
    ]);
    expect(errors).toEqual([]);
  });

  it("reports multiple errors", () => {
    const errors = validateShapes([
      {
        key: "a.weight",
        source: { shape: [100, 200], dtype: "float32" },
        target: { shape: [50, 50], dtype: "float32" },
      },
      {
        key: "b.weight",
        source: { shape: [768], dtype: "float32" },
        target: { shape: [512], dtype: "float32" },
      },
    ]);
    expect(errors).toHaveLength(2);
    expect(errors[0].key).toBe("a.weight");
    expect(errors[1].key).toBe("b.weight");
  });
});
