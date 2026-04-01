import { describe, it, expect } from "vitest";
import { convertKey } from "../src/convert-key.js";

describe("Mission 1: Fix the Broken Test", () => {
  it("converts Linear.weight to linear.w", () => {
    expect(convertKey("encoder.layer.0.Linear.weight")).toBe(
      "encoder.layer.0.linear.w"
    );
  });

  it("converts Linear.bias to linear.b", () => {
    expect(convertKey("encoder.layer.0.Linear.bias")).toBe(
      "encoder.layer.0.linear.b"
    );
  });

  it("converts nested Linear keys", () => {
    expect(convertKey("encoder.layer.2.ffn.Linear.weight")).toBe(
      "encoder.layer.2.ffn.linear.w"
    );
  });
});
