/**
 * TensorBridge CLI — batch convert PyTorch checkpoints.
 *
 * Usage: npx tsx src/cli.ts <directory>
 *
 * Reads all .json checkpoint files in the directory, converts each one,
 * and writes the output as <name>.tb.json.
 *
 * TODO (Mission 5): Implement the CLI.
 *
 * Requirements:
 * - Accept a directory path as the first CLI argument
 * - Find all .json files in the directory (non-recursive)
 * - Convert each file using convert() from ./convert.ts
 * - Write output to <original-name>.tb.json in the same directory
 * - Handle errors gracefully: if a file is corrupt (invalid JSON, missing
 *   required fields), skip it and continue with the next file
 * - Print a summary: "Converted X/Y files. Z errors."
 * - Exit with code 0 if all files converted, code 1 if any errors
 */

console.log("TensorBridge CLI — not yet implemented");
console.log("Usage: npx tsx src/cli.ts <directory>");
process.exit(1);
