import { describe, it, expect } from "vitest";
import { splitQKV } from "../src/split-qkv.js";

describe("Mission 4: QKV Attention Split", () => {
  it("splits a QKV weight tensor into Q, K, V", () => {
    const { converted, errors } = splitQKV([
      { key: "attn.qkv.weight", meta: { shape: [2304, 768], dtype: "float32" } },
    ]);
    expect(errors).toEqual([]);
    expect(converted).toHaveLength(3);
    expect(converted[0].targetKey).toBe("attn.q.weight");
    expect(converted[0].targetMeta.shape).toEqual([768, 768]);
    expect(converted[1].targetKey).toBe("attn.k.weight");
    expect(converted[1].targetMeta.shape).toEqual([768, 768]);
    expect(converted[2].targetKey).toBe("attn.v.weight");
    expect(converted[2].targetMeta.shape).toEqual([768, 768]);
  });

  it("splits a QKV bias tensor into Q, K, V", () => {
    const { converted, errors } = splitQKV([
      { key: "attn.qkv.bias", meta: { shape: [2304], dtype: "float32" } },
    ]);
    expect(errors).toEqual([]);
    expect(converted).toHaveLength(3);
    expect(converted[0].targetKey).toBe("attn.q.bias");
    expect(converted[0].targetMeta.shape).toEqual([768]);
    expect(converted[1].targetKey).toBe("attn.k.bias");
    expect(converted[1].targetMeta.shape).toEqual([768]);
    expect(converted[2].targetKey).toBe("attn.v.bias");
    expect(converted[2].targetMeta.shape).toEqual([768]);
  });

  it("returns error if first dimension is not divisible by 3", () => {
    const { converted, errors } = splitQKV([
      { key: "attn.qkv.weight", meta: { shape: [100, 768], dtype: "float32" } },
    ]);
    expect(errors).toHaveLength(1);
    expect(errors[0]).toContain("not divisible by 3");
    expect(converted).toHaveLength(0);
  });

  it("passes through non-QKV keys unchanged", () => {
    const { converted, errors } = splitQKV([
      { key: "encoder.Linear.weight", meta: { shape: [768, 768], dtype: "float32" } },
    ]);
    expect(errors).toEqual([]);
    expect(converted).toHaveLength(1);
    expect(converted[0].targetKey).toBe("encoder.Linear.weight");
    expect(converted[0].targetMeta.shape).toEqual([768, 768]);
  });

  it("handles multi-head attention variant", () => {
    // 12 heads * 64 dim = 768 per head, 3 * 768 = 2304
    const { converted, errors } = splitQKV([
      { key: "layer.0.attn.qkv.weight", meta: { shape: [2304, 768], dtype: "float32" } },
    ]);
    expect(errors).toEqual([]);
    expect(converted).toHaveLength(3);
    expect(converted[0].targetKey).toBe("layer.0.attn.q.weight");
  });

  it("integrates QKV split with non-QKV entries in same batch", () => {
    const { converted, errors } = splitQKV([
      { key: "attn.qkv.weight", meta: { shape: [2304, 768], dtype: "float32" } },
      { key: "ffn.Linear.weight", meta: { shape: [3072, 768], dtype: "float32" } },
    ]);
    expect(errors).toEqual([]);
    expect(converted).toHaveLength(4); // 3 QKV + 1 passthrough
    expect(converted[3].targetKey).toBe("ffn.Linear.weight");
  });

  it("handles 1-D bias where dim is not divisible by 3", () => {
    const { converted, errors } = splitQKV([
      { key: "attn.qkv.bias", meta: { shape: [100], dtype: "float32" } },
    ]);
    expect(errors).toHaveLength(1);
    expect(errors[0]).toContain("not divisible by 3");
    expect(converted).toHaveLength(0);
  });

  it("preserves dtype in split tensors", () => {
    const { converted } = splitQKV([
      { key: "attn.qkv.weight", meta: { shape: [2304, 768], dtype: "float16" } },
    ]);
    expect(converted[0].targetMeta.dtype).toBe("float16");
    expect(converted[1].targetMeta.dtype).toBe("float16");
    expect(converted[2].targetMeta.dtype).toBe("float16");
  });
});
