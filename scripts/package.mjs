import { execFileSync } from "node:child_process";
import {
  mkdtempSync,
  readFileSync,
  writeFileSync,
  rmSync,
  copyFileSync,
} from "node:fs";
import assert from "node:assert/strict";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
const cwd = mkdtempSync(join(tmpdir(), "scipy-consumer-"));
const npm = process.platform === "win32" ? "npm.cmd" : "npm";
const run = (cmd, args) => execFileSync(cmd, args, { cwd, stdio: "inherit" });
try {
  const [pkg] = JSON.parse(
    execFileSync(
      npm,
      ["pack", "--silent", "--json", "--pack-destination", cwd],
      { encoding: "utf8" },
    ),
  );
  const files = new Set(pkg.files.map((f) => f.path));
  for (const path of [
    "dist/index.js",
    "dist/index.d.ts",
    "LICENSE",
    "NOTICE",
    "README.md",
    "FEATURES.md",
    "examples/trajectory.ts",
  ])
    assert.ok(files.has(path), "Missing " + path);
  assert.ok(
    pkg.files.every(
      (f) =>
        !/^([.]|test\/|src\/|node_modules\/|reference\/cases)/.test(f.path),
    ),
  );
  writeFileSync(
    join(cwd, "package.json"),
    JSON.stringify({ private: true, type: "module" }),
  );
  run(npm, [
    "install",
    "--no-audit",
    "--no-fund",
    "--offline",
    "--ignore-scripts",
    "./" + pkg.filename,
  ]);
  const meta = JSON.parse(
    readFileSync(
      join(cwd, "node_modules/scipy-typescript/package.json"),
      "utf8",
    ),
  );
  assert.equal(Object.keys(meta.dependencies ?? {}).length, 0);
  const paths = Object.keys(meta.exports).filter(
    (p) => p !== "." && p !== "./package.json",
  );
  const imports = paths
    .map((path) => {
      const name = path.slice(2);
      return "import * as " + name + ' from "scipy-typescript/' + name + '"';
    })
    .join("\n");
  const names = paths.map((p) => p.slice(2)).join(",");
  const consumer = `${imports}
import api, { scipy, asMatrix, asVector } from "scipy-typescript"
if (api !== scipy) throw Error("namespace")
const modules: typeof api = { asMatrix, asVector, ${names} }
for (const [key, value] of Object.entries(modules)) {
  if (value !== api[key as keyof typeof api]) throw Error(key)
}
const x: number[] = api.linalg.solve([[2]], new Float64Array([6]))
if (x[0] !== 3) throw Error("solve")
`;
  writeFileSync(join(cwd, "consumer.ts"), consumer);
  const examples = [];
  for (const guide of ["README.md", "FEATURES.md"]) {
    const markdown = readFileSync(
      join(cwd, "node_modules/scipy-typescript", guide),
      "utf8",
    );
    for (const [, snippet] of markdown.matchAll(
      /^```(?:ts|js)\n([\s\S]*?)^```/gm,
    )) {
      const name = "guide-" + examples.length;
      writeFileSync(join(cwd, name + ".ts"), snippet);
      examples.push(name);
    }
  }
  assert.ok(examples.length >= 4);
  copyFileSync("examples/trajectory.ts", join(cwd, "trajectory.ts"));
  const compiler = resolve("node_modules/.bin/tsc");
  writeFileSync(
    join(cwd, "tsconfig.json"),
    JSON.stringify({
      compilerOptions: {
        strict: true,
        target: "ES2022",
        module: "NodeNext",
        verbatimModuleSyntax: true,
        types: [],
      },
      files: [
        "consumer.ts",
        "trajectory.ts",
        ...examples.map((name) => name + ".ts"),
      ],
    }),
  );
  run(compiler, ["-p", "tsconfig.json"]);
  for (const file of [
    "consumer.js",
    "trajectory.js",
    ...examples.map((name) => name + ".js"),
    "node_modules/scipy-typescript/examples/fit.mjs",
    "node_modules/scipy-typescript/examples/spectrum.mjs",
  ])
    run(process.execPath, [file]);
  console.log(
    pkg.filename,
    paths.length + " subpaths",
    pkg.size + " packed bytes",
  );
} finally {
  rmSync(cwd, { recursive: true, force: true, maxRetries: 3 });
}
