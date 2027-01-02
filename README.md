# SciPy TypeScript - Fit curves and solve linear and differential equations

Fit curves to measurements, solve linear systems and integrate differential equations in Node.js or a browser. The library ships as ES modules with double-precision arithmetic and zero runtime dependencies.

Node.js 20+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [Check a solution by substitution](#check-a-solution-by-substitution) · [Features](https://github.com/Lakehouse-Typescript/scipy-typescript/blob/main/FEATURES.md) · [Numerical methods and examples](GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notices](NOTICE)

## Quick start

Run the [curve fit](examples/fit.mjs) and [signal analysis](examples/spectrum.mjs) demos from the repository root.

```sh
npm ci
npm run demo
```

The first demo estimates a half-life of about `0.852` from seven measurements. The second picks out two frequencies in a signal, 40 Hz and 92 Hz.

## Solve a linear system

Find the values of x and y that satisfy both `3x + y = 9` and `x + 2y = 8`. Save the code as `solve.mjs` in the repository root and run `node solve.mjs`.

```js
import { linalg, integrate, stats } from "scipy-typescript";

const x = linalg.solve([[3, 1], [1, 2]], new Float64Array([9, 8]));
const [area, error] = integrate.quad(Math.sin, 0, Math.PI);

console.log(x);                       // [2, 3]
console.log(area, error);             // 2 and an estimated absolute error
console.log(stats.norm.ppf(0.975));   // ≈ 1.96
```

The solution is `[2, 3]`. The remaining lines give the area under half a sine wave (2) and the 97.5th percentile of the standard normal distribution (about 1.96).

## Check a solution by substitution

The [unit price example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/independent-packages.md#calculate-unit-prices) solves two equations and gets `3` and `5`. Substitute the prices into both bundles to recover the original totals, `11` and `13`.

## Install from source

From the repository root, build the package and try it in a temporary project.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
(cd "$app" && node --input-type=module -e "import { linalg } from 'scipy-typescript'; console.log(linalg.solve([[2, 1], [1, 2]], [11, 13]))")
```

The solution is `[3, 5]`.

## Guides

Use `npm pack` for an installable archive. Browser applications can import `dist/index.js` as an ES module.

[Compare distances](FEATURES.md#compare-distances) · [Tensor inputs](GUIDE.md#solve-a-system-from-a-tensor) · [Differential equations](GUIDE.md#locate-a-threshold-crossing) · [Numerical verification](reference/README.md)
