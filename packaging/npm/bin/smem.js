#!/usr/bin/env node
"use strict";
// A launcher: smem is a Python program (the PyPI package `smem-memory`). This finds a way to run it and passes everything through.
//   npx smem-memory serve
//   npx smem-memory create-key "my app"
//   npx smem-memory mcp          (what Claude Desktop runs: needs SMEM_URL and SMEM_API_KEY)
// Order tried: uvx (from uv), pipx, then a python that already has smem-memory installed.
const { spawn, spawnSync } = require("node:child_process");

const PACKAGE = "smem-memory";

function has(cmd, args) {
  const r = spawnSync(cmd, args, { stdio: "ignore" });
  return !r.error && r.status === 0;
}

function pick(has_ = has) {
  if (has_("uvx", ["--version"])) return { cmd: "uvx", prefix: ["--from", PACKAGE, "smem"], name: "uvx" };
  if (has_("pipx", ["--version"])) return { cmd: "pipx", prefix: ["run", "--spec", PACKAGE, "smem"], name: "pipx" };
  for (const py of ["python3", "python"]) {
    if (has_(py, ["-c", "import smem.cli"])) return { cmd: py, prefix: ["-m", "smem.cli"], name: py };
  }
  return null;
}

const HELP = `smem needs Python. Install one of these, then run this again:
  - uv   (recommended)  https://docs.astral.sh/uv/
  - pipx                https://pipx.pypa.io/
  - or:  pip install ${PACKAGE}
`;

function main(argv, has_ = has) {
  const runner = pick(has_);
  if (!runner) {
    process.stderr.write(HELP);
    return 1;
  }
  const child = spawn(runner.cmd, [...runner.prefix, ...argv], { stdio: "inherit" });
  for (const sig of ["SIGINT", "SIGTERM"]) process.on(sig, () => child.kill(sig));
  child.on("error", (e) => {
    process.stderr.write(`smem: could not start ${runner.name}: ${e.message}\n`);
    process.exit(1);
  });
  child.on("exit", (code, signal) => process.exit(signal ? 1 : code ?? 1));
  return null;
}

module.exports = { pick, main, HELP };

if (require.main === module) {
  const code = main(process.argv.slice(2));
  if (code !== null) process.exit(code);
}
