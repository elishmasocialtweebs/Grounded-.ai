"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const { pick } = require("../bin/smem.js");

const BIN = path.join(__dirname, "..", "bin", "smem.js");

// A folder of fake commands, so the test does not depend on what is installed on this computer.
function fakeBin(tools) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "smem-npm-"));
  for (const [name, body] of Object.entries(tools)) {
    const f = path.join(dir, name);
    fs.writeFileSync(f, `#!/bin/sh\n${body}\n`);
    fs.chmodSync(f, 0o755);
  }
  return dir;
}
function run(dir, args, extraEnv = {}) {
  return spawnSync(process.execPath, [BIN, ...args], { env: { PATH: dir, ...extraEnv }, encoding: "utf8" });
}

test("prefers uvx and passes the arguments through unchanged", () => {
  const dir = fakeBin({ uvx: 'if [ "$1" = "--version" ]; then exit 0; fi; echo "uvx:$@"', pipx: "exit 0", python3: "exit 0" });
  const r = run(dir, ["create-key", "my app", "--x"]);
  assert.strictEqual(r.status, 0);
  assert.strictEqual(r.stdout.trim(), "uvx:--from smem-memory smem create-key my app --x");
});

test("falls back to pipx when uv is missing", () => {
  const dir = fakeBin({ pipx: 'if [ "$1" = "--version" ]; then exit 0; fi; echo "pipx:$@"' });
  assert.strictEqual(run(dir, ["version"]).stdout.trim(), "pipx:run --spec smem-memory smem version");
});

test("uses a python that already has smem installed, and skips one that does not", () => {
  const without = fakeBin({ python3: 'echo no >&2; exit 1' });
  assert.strictEqual(pick((c, a) => c === "python3" && a[0] === "-c" ? false : false), null);
  const dir = fakeBin({ python3: 'if [ "$1" = "-c" ]; then exit 0; fi; echo "py:$@"' });
  assert.strictEqual(run(dir, ["serve"]).stdout.trim(), "py:-m smem.cli serve");
  assert.strictEqual(run(without, ["serve"]).status, 1);
});

test("explains what to install when nothing is available, and exits with an error", () => {
  const r = run(fakeBin({}), ["version"]);
  assert.strictEqual(r.status, 1);
  assert.match(r.stderr, /uv/);
  assert.match(r.stderr, /pipx/);
  assert.match(r.stderr, /pip install smem-memory/);
});

test("passes the exit code of the program through", () => {
  const dir = fakeBin({ uvx: 'if [ "$1" = "--version" ]; then exit 0; fi; exit 7' });
  assert.strictEqual(run(dir, ["backup"]).status, 7);
});

test("forwards standard input, which the MCP server needs", () => {
  const dir = fakeBin({ uvx: 'if [ "$1" = "--version" ]; then exit 0; fi; /bin/cat' });
  const r = spawnSync(process.execPath, [BIN, "mcp"], { env: { PATH: dir }, input: '{"jsonrpc":"2.0"}', encoding: "utf8" });
  assert.strictEqual(r.stdout, '{"jsonrpc":"2.0"}');
});

test("the npm package ships the same license as the project", () => {
  const here = fs.readFileSync(path.join(__dirname, "..", "LICENSE"), "utf8");
  const root = fs.readFileSync(path.join(__dirname, "..", "..", "..", "LICENSE"), "utf8");
  assert.strictEqual(here, root);
  assert.match(here, /^MIT License/);
});

test("the package file names the right bins and publishes only what it needs", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "package.json"), "utf8"));
  assert.deepStrictEqual(Object.keys(pkg.bin).sort(), ["smem", "smem-memory"]);
  assert.deepStrictEqual(pkg.files, ["bin/smem.js", "README.md", "LICENSE"]);
  assert.strictEqual(pkg.name, "smem-memory");
});
