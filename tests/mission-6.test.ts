import { describe, it, expect } from "vitest";
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";

// Mission 6 tests a streaming converter that processes NDJSON manifests
// line-by-line instead of loading the entire state dict into memory.
//
// The candidate must implement: src/stream-convert.ts
// export async function streamConvert(inputPath: string, outputPath: string): Promise<ConversionResult>

describe("Mission 6: Streaming Large Models", () => {
  let tmpDir: string;

  function createNdjsonManifest(entries: Array<{ key: string; shape: number[]; dtype: string }>): string {
    return entries.map((e) => JSON.stringify(e)).join("\n") + "\n";
  }

  async function importStreamConvert() {
    try {
      const mod = await import("../src/stream-convert.js");
      return mod.streamConvert as (
        inputPath: string,
        outputPath: string
      ) => Promise<{ entries: Array<{ sourceKey: string; targetKey: string }>; errors: string[] }>;
    } catch {
      return null;
    }
  }

  beforeEach(() => {
    tmpDir = mkdtempSync(join(tmpdir(), "tb-stream-"));
  });

  afterEach(() => {
    rmSync(tmpDir, { recursive: true, force: true });
  });

  it("converts an NDJSON manifest to output file", async () => {
    const streamConvert = await importStreamConvert();
    expect(streamConvert).not.toBeNull();
    if (!streamConvert) return;

    const manifest = createNdjsonManifest([
      { key: "layer.0.Linear.weight", shape: [768, 768], dtype: "float32" },
      { key: "Embedding.weight", shape: [30522, 768], dtype: "float32" },
    ]);
    const inputPath = join(tmpDir, "manifest.ndjson");
    const outputPath = join(tmpDir, "output.ndjson");
    writeFileSync(inputPath, manifest);

    const result = await streamConvert(inputPath, outputPath);
    expect(result.entries.length).toBe(2);
    expect(result.errors).toEqual([]);

    // Verify output file was written
    const outputContent = readFileSync(outputPath, "utf-8");
    const lines = outputContent.trim().split("\n");
    expect(lines.length).toBe(2);
  });

  it("processes entries one at a time (line-by-line)", async () => {
    const streamConvert = await importStreamConvert();
    expect(streamConvert).not.toBeNull();
    if (!streamConvert) return;

    // Create a manifest with many entries
    const entries = Array.from({ length: 100 }, (_, i) => ({
      key: `layer.${i}.Linear.weight`,
      shape: [768, 768],
      dtype: "float32",
    }));
    const inputPath = join(tmpDir, "large.ndjson");
    const outputPath = join(tmpDir, "large-output.ndjson");
    writeFileSync(inputPath, createNdjsonManifest(entries));

    const result = await streamConvert(inputPath, outputPath);
    expect(result.entries.length).toBe(100);

    const outputContent = readFileSync(outputPath, "utf-8");
    const outputLines = outputContent.trim().split("\n");
    expect(outputLines.length).toBe(100);
  });

  it("handles malformed lines gracefully", async () => {
    const streamConvert = await importStreamConvert();
    expect(streamConvert).not.toBeNull();
    if (!streamConvert) return;

    const manifest = [
      JSON.stringify({ key: "layer.0.Linear.weight", shape: [768, 768], dtype: "float32" }),
      "not valid json",
      JSON.stringify({ key: "Embedding.weight", shape: [30522, 768], dtype: "float32" }),
    ].join("\n") + "\n";

    const inputPath = join(tmpDir, "mixed.ndjson");
    const outputPath = join(tmpDir, "mixed-output.ndjson");
    writeFileSync(inputPath, manifest);

    const result = await streamConvert(inputPath, outputPath);
    expect(result.entries.length).toBe(2);
    expect(result.errors.length).toBe(1);
  });

  it("applies key conversion to streamed entries", async () => {
    const streamConvert = await importStreamConvert();
    expect(streamConvert).not.toBeNull();
    if (!streamConvert) return;

    const manifest = createNdjsonManifest([
      { key: "Embedding.weight", shape: [30522, 768], dtype: "float32" },
    ]);
    const inputPath = join(tmpDir, "keys.ndjson");
    const outputPath = join(tmpDir, "keys-output.ndjson");
    writeFileSync(inputPath, manifest);

    const result = await streamConvert(inputPath, outputPath);
    expect(result.entries[0].targetKey).toBe("embed.w");
  });
});
