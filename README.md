# SciPy TypeScript — Scientific computing in JavaScript

Fit models, solve differential equations, analyze signals and work with dense or sparse data in TypeScript. The package runs in Node.js 20+ and modern browsers using ES modules, double-precision arithmetic and zero runtime dependencies.

[API guide](FEATURES.md) · [Fit a decay curve](examples/fit.mjs) · [Find spectral peaks](examples/spectrum.mjs) · [Track a trajectory](examples/trajectory.ts) · [Numerical verification](reference/README.md)

## Quick start

From this checkout, install the development tools and run the examples.

```sh
npm ci
npm run demo
npm pack
```

Install the local archive in a consuming project with `npm install /path/to/scipy-typescript-0.1.0.tgz`. Save the following example as `solve.mjs` and run `node solve.mjs`.

```js
import { linalg, integrate, stats } from "scipy-typescript";

const x = linalg.solve([[3, 1], [1, 2]], new Float64Array([9, 8]));
const [area, error] = integrate.quad(Math.sin, 0, Math.PI);

console.log(x);                       // [2, 3]
console.log(area, error);             // 2 and an estimated absolute error
console.log(stats.norm.ppf(0.975));   // 1.959963984540054
```

Use `import scipy from "scipy-typescript"` for the complete namespace, or import a specific routine with `import { brentq } from "scipy-typescript/optimize"`. Browser projects can resolve the package through a bundler or serve `dist` as ES modules and import its `index.js`.

## Solve a system from a tensor

With `pytorch-typescript` installed alongside this package, use `asMatrix` and `asVector` to read tensor coordinates into ordinary arrays. The same helpers accept `numpy-typescript` views, including transposes and reversed slices.

```js
import { asMatrix, asVector, linalg } from "scipy-typescript";
import { tensor } from "pytorch-typescript";

const coefficients = tensor([[2, 1], [1, 2]]);
const totals = tensor([11, 13]);
console.log(linalg.solve(asMatrix(coefficients), asVector(totals))); // [3, 5]
```

The conversion takes a snapshot. Further calculations on these rows leave the original tensor and its gradients intact.

## Compare a query with known observations

Each row of `cdist` contains the distances from one query to the reference rows, in their original order. Use `KDTree.query` to request just the nearest neighbors. Both use Euclidean distance by default.

```js
import { spatial } from "scipy-typescript";

const points = [[0, 0], [3, 4], [6, 8]];
console.log(spatial.distance.cdist([[0, 0]], points)); // [[0, 5, 10]]
console.log(new spatial.KDTree(points).query([0, 0], 2)); // [[0, 5], [0, 1]]
```

## Estimate a half-life

The [curve fitting example](examples/fit.mjs) fits seven readings to a decaying exponential with a constant baseline. Its fitted rate is about 0.8133 per time unit, giving a half-life of about 0.8523 time units.

```ts
import { optimize } from "scipy-typescript";

const time = [0, 0.5, 1, 1.5, 2, 3, 4];
const readings = [5.01, 3.66, 2.79, 2.20, 1.83, 1.36, 1.18];
const [params, covariance] = optimize.curve_fit(
  (t, amplitude, rate, baseline) => baseline + amplitude * Math.exp(-rate * t),
  time, readings,
  { p0: [4, 1, 1], bounds: [0, Infinity] }
);
console.log(Math.log(2) / params[1], Math.sqrt(covariance[1][1]));
```

## Locate a threshold crossing

Events locate roots between integration steps. The event below ends the integration when the state falls to half its initial value.

```ts
import { integrate } from "scipy-typescript";

const half: integrate.OdeEvent = (_, [value]) => value - 0.5;
half.direction = -1;
half.terminal = true;
const solution = integrate.solve_ivp(
  (_, [value]) => [-value], [0, 3], [1],
  { events: half, rtol: 1e-9, atol: 1e-11 }
);
if (solution.status === 1) console.log(solution.t_events[0][0]); // ≈ 0.693147
```

## Compare groups of observations

Use cosine distance to compare the direction of two vectors. Vectors pointing the same way have distance 0, perpendicular vectors have distance 1 and opposite vectors have distance 2.

```js
import { spatial } from "scipy-typescript";

const samples = [[1, 0], [0, 1], [-1, 0]];
const { cdist, pdist } = spatial.distance;
console.log(cdist([[2, 0]], samples, "cosine")); // [[0, 1, 2]]
console.log(pdist(samples, "cosine")); // [1, 2, 1]
```

`cdist` returns one row per query. `pdist` compares pairs within one collection and stores each pair once, in the order (0, 1), (0, 2), (1, 2) here.

## Choose a module

| Task | Modules |
| --- | --- |
| Solve systems, decompose matrices and traverse graphs | `linalg`, `sparse` |
| Integrate, differentiate, interpolate and optimize | `integrate`, `differentiate`, `interpolate`, `optimize` |
| Analyze samples and evaluate probabilities | `stats`, `special` |
| Transform signals and process images | `fft`, `signal`, `ndimage` |
| Find neighbors, measure distances and group observations | `spatial`, `cluster` |
| Look up physical constants and exchange matrices | `constants`, `io` |

This independent implementation covers the [documented subset](FEATURES.md) of the [SciPy API](https://docs.scipy.org/doc/scipy/reference/). It uses familiar module and function names, typed options objects, plain arrays and typed arrays. The API guide describes supported dimensions, numerical methods and result shapes. Computation is synchronous. Browser applications can move long calculations into a Web Worker.

## Local checks

| Command | Purpose |
| --- | --- |
| `npm run build` | Compile ES modules and TypeScript declarations |
| `npm run typecheck` | Check source, public signatures and type constraints under strict TypeScript |
| `npm test` | Run unit tests and recorded SciPy comparisons |
| `npm run test:parity` | Compare with the included numerical reference data |
| `npm run test:live` | Generate fresh cases with Python SciPy and verify two-way Matrix Market exchange |
| `npm run test:stress` | Check rank-deficient SVDs, nearest-neighbor queries and a 10,000-row sparse solve |
| `npm run test:browser` | Run examples and numerical checks in headless Chrome. Set `CHROME` to select the executable |
| `npm run test:package` | Install a packed archive offline and compile and run a clean consumer |
| `npm run coverage` | Measure local line, function and branch coverage with Node.js 24 |
| `npm run bench` | Time common workloads using seven-run medians |

See [Numerical verification](reference/README.md) for the Python environment, tolerances and larger local runs.

## License

[Apache-2.0](LICENSE). [NOTICE](NOTICE) credits SciPy for the reference data and numerical coefficients.
