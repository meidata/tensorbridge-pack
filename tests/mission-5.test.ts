import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { mkdtempSync, writeFileSync, readFileSync, rmSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { execSync } from "node:child_process";

function runCli(dir: string): { stdout: string; exitCode: number } {
  try {
    const stdout = execSync(`npx tsx src/cli.ts "${dir}"`, {
      cwd: join(import.meta.dirname, ".."),
      encoding: "utf-8",
      timeout: 15_000,
    });
    return { stdout, exitCode: 0 };
  } catch (err: unknown) {
    const e = err as { stdout?: string; status?: number };
    return { stdout: e.stdout ?? "", exitCode: e.status ?? 1 };
  }
}

describe("Mission 5: Batch Conversion CLI", () => {
  let tmpDir: string;

  beforeEach(() => {
    tmpDir = mkdtempSync(join(tmpdir(), "tb-cli-"));
  });

  afterEach(() => {
    rmSync(tmpDir, { recursive: true, force: true });
  });

  it("converts valid checkpoint files", () => {
    const checkpoint = {
      "layer.0.Linear.weight": { shape: [768, 768], dtype: "float32" },
      "Embedding.weight": { shape: [30522, 768], dtype: "float32" },
    };
    writeFileSync(join(tmpDir, "model.json"), JSON.stringify(checkpoint));

    const { stdout, exitCode } = runCli(tmpDir);
    expect(exitCode).toBe(0);
    expect(stdout).toContain("Converted 1/1");

    const output = JSON.parse(readFileSync(join(tmpDir, "model.tb.json"), "utf-8"));
    expect(output.entries).toBeDefined();
    expect(output.entries.length).toBeGreaterThan(0);
  });

  it("handles corrupt files gracefully", () => {
    writeFileSync(join(tmpDir, "good.json"), JSON.stringify({
      "layer.0.Linear.weight": { shape: [768, 768], dtype: "float32" },
    }));
    writeFileSync(join(tmpDir, "corrupt.json"), "not valid json {{{");

    const { stdout, exitCode } = runCli(tmpDir);
    expect(exitCode).toBe(1);
    expect(stdout).toContain("1 error");
    // Good file should still be converted
    expect(() => readFileSync(join(tmpDir, "good.tb.json"))).not.toThrow();
  });

  it("writes correct output format", () => {
    const checkpoint = {
      "Embedding.weight": { shape: [30522, 768], dtype: "float32" },
    };
    writeFileSync(join(tmpDir, "tiny.json"), JSON.stringify(checkpoint));

    runCli(tmpDir);

    const output = JSON.parse(readFileSync(join(tmpDir, "tiny.tb.json"), "utf-8"));
    expect(output).toHaveProperty("entries");
    expect(output).toHaveProperty("errors");
    expect(output.entries[0]).toHaveProperty("sourceKey");
    expect(output.entries[0]).toHaveProperty("targetKey");
  });

  it("prints summary with correct counts", () => {
    writeFileSync(join(tmpDir, "a.json"), JSON.stringify({
      "Linear.weight": { shape: [768, 768], dtype: "float32" },
    }));
    writeFileSync(join(tmpDir, "b.json"), JSON.stringify({
      "Embedding.weight": { shape: [30522, 768], dtype: "float32" },
    }));

    const { stdout } = runCli(tmpDir);
    expect(stdout).toContain("Converted 2/2");
    expect(stdout).toContain("0 error");
  });

  it("handles empty directory", () => {
    const emptyDir = mkdtempSync(join(tmpdir(), "tb-empty-"));
    const { stdout, exitCode } = runCli(emptyDir);
    expect(exitCode).toBe(0);
    expect(stdout).toContain("Converted 0/0");
    rmSync(emptyDir, { recursive: true, force: true });
  });
});
