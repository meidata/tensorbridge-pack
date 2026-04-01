import { describe, it, expect } from "vitest";
import { convertKey } from "../src/convert-key.js";

describe("Mission 2: Add LayerNorm Mapping", () => {
  it("converts layernorm.weight to ln.gamma", () => {
    expect(convertKey("encoder.layer.0.layernorm.weight")).toBe(
      "encoder.layer.0.ln.gamma"
    );
  });

  it("converts layernorm.bias to ln.beta", () => {
    expect(convertKey("encoder.layer.0.layernorm.bias")).toBe(
      "encoder.layer.0.ln.beta"
    );
  });

  it("handles layernorm with layer prefix", () => {
    expect(convertKey("decoder.layer.3.layernorm.weight")).toBe(
      "decoder.layer.3.ln.gamma"
    );
  });

  it("does not affect other keys", () => {
    expect(convertKey("Embedding.weight")).toBe("embed.w");
    expect(convertKey("encoder.layer.0.Linear.weight")).toContain("linear");
  });
});
