# SciPy TypeScript — Numerical computing for Node.js and browsers

Solve linear systems, fit curves and integrate differential equations in TypeScript or JavaScript. The library uses double-precision arithmetic and ships as ES modules with zero runtime dependencies.

Node.js 20+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/scipy-typescript/blob/main/FEATURES.md) · [Numerical methods and examples](GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notices](NOTICE)

## Quick start

From the checkout, run the [curve fit](examples/fit.mjs) and [signal analysis](examples/spectrum.mjs) demos.

```sh
npm ci
npm run demo
```

Save this as `solve.mjs` in the built checkout and run `node solve.mjs`. The linear system has solution `[2, 3]`. The area under one half-cycle of sine is 2.

```js
import { linalg, integrate, stats } from "scipy-typescript";

const x = linalg.solve([[3, 1], [1, 2]], new Float64Array([9, 8]));
const [area, error] = integrate.quad(Math.sin, 0, Math.PI);

console.log(x);                       // [2, 3]
console.log(area, error);             // 2 and an estimated absolute error
console.log(stats.norm.ppf(0.975));   // ≈ 1.96
```

## Guides

Use `npm pack` for an installable archive. Browser applications can import `dist/index.js` as an ES module.

[Compare distances](FEATURES.md#compare-distances) · [Tensor inputs](GUIDE.md#solve-a-system-from-a-tensor) · [Differential equations](GUIDE.md#locate-a-threshold-crossing) · [Numerical verification](reference/README.md)
