# API guide

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Guide](GUIDE.md)

[Inputs and results](#inputs-and-results) · [Dense linear algebra](#dense-linear-algebra) · [Integration and differentiation](#integration-and-differentiation) · [Optimization](#optimization) · [Interpolation](#interpolation) · [Statistics and special functions](#statistics-and-special-functions) · [Fourier analysis and signal processing](#fourier-analysis-and-signal-processing) · [Sparse matrices, graphs and exchange](#sparse-matrices-graphs-and-exchange) · [Spatial data, clustering and images](#spatial-data-clustering-and-images)

[Examples](examples) · [Reference checks](reference/README.md)

## Inputs and results

Each named module is available from the package root and its own subpath. For example, `import { linalg } from "scipy-typescript"` and `import * as linalg from "scipy-typescript/linalg"` share the same implementation.

- `Vector` accepts one-dimensional arrays and numeric typed arrays. `Matrix` accepts a rectangular array of rows, including typed rows. Most routines consume finite real values and return fresh JavaScript arrays.
- `asVector(view)` and `asMatrix(view)` copy finite values from a view with `shape` and `get(...indices)` in logical order. This includes `pytorch-typescript` tensors and transposed or reversed `numpy-typescript` arrays.
- Scalar functions and distribution methods take individual numbers. Use `Array.from(values, x => stats.norm.cdf(x))` to evaluate a collection.
- Options use SciPy spellings such as `maxiter`, `equal_var` and `t_eval`. Tuples support destructuring. Iterative procedures return named fields that describe the final iterate and convergence.
- Catch `RangeError` for shape and option details and `linalg.LinAlgError` for singular systems or decomposition convergence. Special functions and distributions use IEEE values such as `NaN` and `Infinity` at domain boundaries.

## Dense linear algebra

| Routine | Result and method |
| --- | --- |
| `expm(A)` | Matrix exponential by scaling and squaring with a degree-13 Padé approximant. |
| `solve(A, b)`, `inv`, `det` | Partial-pivoting LU on a square real matrix. A right-hand side can be a vector or a matrix of columns. |
| `lu`, `lu_factor`, `lu_solve` | `[P, L, U]` satisfies `A = P L U`. Reuse `[lu, piv]` from `lu_factor` for successive vector solves. |
| `solve_triangular`, `cholesky`, `cho_solve` | Choose the lower triangle with `{ lower: true }`. The upper Cholesky factor is the default. Pass `[factor, lower]` and a vector to `cho_solve`. |
| `qr` | Householder reflectors give `[Q, R]`. Use `{ mode: "economic" }` for the reduced factorization. |
| `svd`, `svdvals` | One-sided Jacobi iteration. `[U, s, Vh]` uses descending singular values. Use `{ full_matrices: false }` for the thin form. |
| `eigh`, `eigvalsh` | Real symmetric eigenproblems. Eigenvalues are ascending and eigenvectors are columns. The lower triangle supplies the default input. |
| `lstsq`, `pinv`, `orth`, `null_space` | SVD-based least squares, pseudoinverse and orthonormal bases. `lstsq` returns `[x, residuals, rank, singularValues]` for a vector target. The residual array contains the squared residual norm for an overdetermined full-rank fit. |
| `norm`, `matmul`, `matvec`, `toeplitz`, `hilbert`, `block_diag` | Vector and matrix norms, products and structured matrix construction. |

The default pseudoinverse cutoff scales with the largest singular value, machine epsilon and the larger matrix dimension. Set `atol` and `rtol` for a problem-specific rank threshold. Use `solve` for square systems and `lstsq` for rectangular or rank-deficient systems.

## Integration and differentiation

- `integrate.quad(f, a, b, options)` returns `[value, estimatedAbsoluteError]`. Adaptive 7/15 Gauss–Kronrod panels support finite, infinite and reversed intervals. Supply `points` on finite intervals for known discontinuities. Set `epsabs`, `epsrel` and the panel `limit`. Reaching the limit raises an error. `dblquad(f, a, b, g, h)` evaluates `f(y, x)` between constant or callable inner limits.
- `trapezoid`, `simpson`, `cumulative_trapezoid` and `cumulative_simpson` take a sample vector plus a coordinate vector or `{ x, dx, initial }`. `x` takes precedence over the default spacing of 1. Use `initial: 0` on cumulative calls to align output with the samples.
- `solve_ivp(rhs, [t0, t1], y0, options)` uses adaptive Dormand–Prince RK45 for nonstiff systems. `rhs(t, y)` returns one derivative per state component. The result contains times `t`, component-major values `y[component][sample]`, evaluation count `nfev`, `success`, `status` and `message`. Status 0 marks the interval end, 1 a terminal event and −1 a step limit or resolution constraint.
- Set `t_eval` in integration order or use `dense_output: true` and call `sol(t)` inside the integrated interval. Set `rtol`, scalar or per-component `atol`, `first_step`, `max_step` and `max_steps`. Event functions may have `direction` and `terminal` properties. Sign changes give `t_events` and `y_events`. A smaller `max_step` helps resolve closely spaced roots.
- For large time origins such as epoch milliseconds, automatic stepping accounts for the spacing between representable times in the integration direction. Choose an explicit `first_step` or `max_step` large enough to advance the clock.
- `differentiate.derivative` uses fourth-order differences and extrapolation. Inspect `df`, `error`, `status`, `success`, `nit` and `nfev`. Use `step_direction: 1` or `-1` at a boundary. `gradient` returns a vector. `jacobian` and `hessian` return `{ df, nfev }` with numerical derivative matrices.

## Optimization

| Task | Calling convention |
| --- | --- |
| Assignment | `linear_sum_assignment(costs, { maximize })` accepts rectangular row arrays, strided numeric buffers and two-dimensional NumPy views. The default minimizes total cost. Use positive infinity for pairs to exclude, or negative infinity with `maximize: true`. The result pairs indices in ascending row order. |
| Scalar roots | `brentq(f, a, b)`, `bisect(f, a, b)` and `newton(f, x0, { fprime })` return numbers and raise on failed convergence. Newton uses a secant step when given just initial guesses. `root_scalar` returns `root`, `converged`, `iterations`, `function_calls`, `flag` and `method`. |
| Scalar minimum | `minimize_scalar(f, { bounds: [lo, hi] })` combines parabolic and golden-section steps. A starting `bracket` enables expansion. |
| Multivariate minimum | `minimize(f, x0, { method, jac, tol, maxiter })` supports BFGS with an analytic or numerical gradient and derivative-free Nelder–Mead. Inspect `x`, `fun`, `success`, `message`, `nit` and `nfev`. `rosen` and `rosen_der` provide a benchmark objective and gradient. |
| Residuals | `least_squares(residual, x0, options)` uses damped Gauss–Newton with projected bounds. Set `bounds: [lower, upper]` using scalars or vectors, `jac`, `ftol`, `gtol`, `xtol` and `max_nfev`. The cost is half the squared residual norm. `nfev` counts trial residual calls and `njev` counts Jacobian evaluations. |
| Systems and fitting | `root(fun, x0)` checks the final residual of a square system. `curve_fit(model, x, y, { p0, sigma, absolute_sigma, bounds })` evaluates `model(x, ...parameters)` at each sample and returns `[parameters, covariance]`. Positive `sigma` values specify per-sample measurement deviations. |

## Interpolation

`interpolate.interp1d(x, y, options)` returns a callable for a scalar or vector query. Select `linear`, `nearest`, `previous`, `next` or `cubic`. The default checks domain bounds. Choose `fill_value: "extrapolate"` for continuation or `bounds_error: false` with a scalar or a pair of fill values.

The spline constructors accept strictly increasing knots. Call `evaluate(x, nu)` for values or derivatives, `derivative(nu)` for a callable and `integrate(a, b)` for an exact piecewise-polynomial integral.

- `CubicSpline` supports not-a-knot, natural and clamped boundary conditions. Pass `bc_type: [leftSlope, rightSlope]` to choose endpoint slopes.
- `CubicHermiteSpline` takes the knot derivatives as its third argument. `PchipInterpolator` selects slopes for shape preservation. `Akima1DInterpolator` supports `"akima"` and `"makima"` and defaults to in-domain evaluation.
- `RegularGridInterpolator([x, y], values, options)` supports linear and nearest interpolation on ascending or descending 2-D grids. Its `evaluate` method accepts rows of coordinate pairs. A single row or column defines one coordinate on that axis. Use `{ bounds_error: false, fill_value: null }` to extend its value along that axis.

## Statistics and special functions

`stats.describe` reports count, extrema, mean, variance, skewness and excess kurtosis. Sample functions include `sem`, `skew`, `kurtosis`, `zscore`, `gmean`, `hmean`, `iqr`, `median_abs_deviation`, `trim_mean`, `mode`, `rankdata`, `entropy` and one-dimensional `gaussian_kde`. Where available, choose `nan_policy` from `propagate`, `omit` or `raise`.

`mannwhitneyu` uses exact rank counts for small untied samples and a tie-corrected normal approximation for larger samples. Select `method` and `use_continuity` to control inference.

`pearsonr`, `spearmanr`, `ttest_1samp`, `ttest_rel`, `ttest_ind`, `f_oneway`, `chisquare` and `chi2_contingency` return named statistics and p-values. Set `equal_var: false` for Welch’s t-test. Correlation and t-tests accept `alternative` values `two-sided`, `less` and `greater`. `linregress` returns slope, intercept, correlation, p-value and both standard errors.

| Distribution | Arguments after the value or probability |
| --- | --- |
| `norm`, `expon`, `uniform` | `loc = 0, scale = 1` |
| `t`, `chi2` | `df` |
| `f` | Numerator and denominator degrees of freedom |
| `gamma` | `shape, loc = 0, scale = 1` |
| `beta` | Two positive shape parameters |
| `binom` | `n, p` |
| `poisson` | `mu` |

Use `pdf` for densities, `pmf` for discrete masses, `cdf` for lower tails, `sf` for upper tails and `ppf` for quantiles. For small probabilities, use direct survival functions and inverse survival functions where available. `norm.logcdf` and `norm.logsf` retain information in the far tails.

`special` includes gamma and positive-shape beta functions, their regularized incomplete forms and complements, digamma, error functions and inverses, normal CDFs and inverses, entropy terms, sigmoid and logit, stable softmax, log-sum-exp, factorials, combinations and permutations.

## Fourier analysis and signal processing

- `fft.fft`, `ifft`, `rfft`, `irfft` and the corresponding 2-D transforms accept real samples or complex values `{ re, im }` as appropriate. A number specifies a 1-D length or use `{ n, norm }`. The 2-D shape option is `s`. Norms are `backward`, `forward` and `ortho`. For odd-length real data pass the original length to `irfft`. Radix-2 and Bluestein algorithms cover arbitrary lengths.
- `dct`, `dst`, `idct` and `idst` implement type-II transforms and their inverses. Use `fftfreq`, `rfftfreq`, `fftshift`, `ifftshift` and `next_fast_len` to prepare frequency axes and lengths.
- `signal` provides real 1-D convolution, correlation, lag indices, detrending, median filtering, Savitzky–Golay smoothing and derivatives, and peak detection. `find_peaks` returns `[indices, properties]`. Select by height, threshold, distance, prominence, width and plateau size.
- `butter` and `firwin` design digital low-pass and high-pass filters. `freqz` returns the frequencies and complex response. Transfer-function coefficients work best for moderate filter orders.
- `lfilter` accepts a fourth argument for initial state and then returns `[samples, finalState]`. `lfilter_zi(b, a)` computes the steady state for a unit step in linear time and throws `LinAlgError` if the denominator coefficients sum to zero. For a constant input of amplitude `x`, use `lfilter_zi(b, a).map(z => x * z)`. `filtfilt` applies forward and reverse filtering with odd endpoint extension.
- `periodogram` and `welch` return `[frequencies, power]` for real one-sided spectra. Pass the sampling frequency as `fs`. Choose `scaling: "density"` for power per frequency unit or `"spectrum"` for bin power. `windows` offers rectangular, Hann, Hamming, Blackman, Bartlett, Gaussian and Tukey tapers.

## Sparse matrices, graphs and exchange

```ts
import { sparse, io } from "scipy-typescript";

const a = sparse.diags([[-1], [2], [-1]], [-1, 0, 1], [4, 4]);
const b = [1, 0, 0, 1];
const [x, info] = sparse.linalg.cg(a, b);
console.log(x, info); // [1, 1, 1, 1] and 0
const text = io.mmwrite(a);
const restored = io.mmread(text);
if (sparse.issparse(restored)) console.log(restored.nnz); // 10
```

`csr_matrix`, `csr_array`, `coo_matrix(data, rows, columns, shape)`, `eye`, `identity`, `diags` and `kron` produce canonical CSR storage. Duplicate coordinates add, and storage retains nonzero sums. Use `matvec`, `dot`, `add`, scalar `multiply`, `diagonal`, `get`, `T` and `toarray`.

`sparse.linalg.spsolve` uses sparse elimination with partial pivoting. `cg` targets positive definite systems and supports a matrix-free `{ shape, matvec }` operator and a preconditioner `M`. Its info code is 0 for convergence, positive for an iteration limit and −1 for breakdown. `sparse.csgraph` provides Dijkstra distances, weakly connected components and graph Laplacians. Stored entries define edges.

`io.mmread` and `io.mmwrite` exchange Matrix Market text in memory. Coordinate input yields CSR and array input yields a dense matrix. The reader accepts real, integer and coordinate pattern data with general, symmetric and skew-symmetric storage. `mminfo` returns dimensions, entry count and storage metadata.

## Spatial data, clustering and images

- `spatial.distance.pdist` returns upper-triangle distances and `squareform` converts between condensed and square forms. `cdist` computes cross-distances. Supported metrics include Euclidean, squared Euclidean, city block, Chebyshev, Minkowski, cosine, correlation, Canberra, Bray–Curtis, Hamming, Jaccard and Jensen–Shannon. Custom pair functions are welcome.
- Compare histograms with `spatial.distance.jensenshannon(a, b, 2)` for a distance from zero to one. Supply nonnegative counts with a positive total in each row. The pairwise metric `"jensenshannon"` uses natural logarithms and reuses each row’s total across comparisons.
- `new spatial.KDTree(points)` indexes rows. `query(point, k)` returns distances and indices, scalars for one neighbor and arrays for multiple neighbors. Missing neighbors use `Infinity` and index `tree.n`. Radius queries use `query_ball_point` and `query_pairs`. Planar `ConvexHull` exposes vertices, edges, perimeter as `area` and enclosed area as `volume`.
- `cluster.hierarchy.linkage` accepts observations or condensed distances. Choose single, complete, average, weighted, centroid, median or Ward linkage. Once pairwise distances are available, all seven methods use O(n²) storage and O(n² log n) worst-case time for n observations. Ties go to the first pair in condensed order, with each merged cluster keeping the earlier of its two positions. Use `leaves_list`, `cophenet` and `fcluster` with `distance` or `maxclust` cuts. `cluster.vq` provides whitening, vector quantization and `kmeans2` with supplied centers or seeded k-means++ initialization.
- `ndimage` operates on rectangular 2-D arrays. Apply convolution, correlation, Gaussian, uniform, minimum, maximum, median, Sobel, Prewitt and Laplacian filters. Boundary modes include reflect, mirror, nearest, wrap and constant. Binary dilation, erosion, opening, closing and labeling use numeric masks. `gaussian_filter1d` and `uniform_filter1d` take vectors.
- `minimum_filter` and `maximum_filter` accept a square size or `[height, width]`. Both run in linear time in the number of pixels, even for windows larger than the image. For example, `ndimage.maximum_filter(image, [1, 31])` takes the maximum of 31 samples along each row.
- `constants` exports physical constants and unit conversions. Use `find`, `value`, `unit` and `precision` for CODATA records, `convert_temperature` for temperature scales, and `lambda2nu` or `nu2lambda` for wavelength and frequency.

### Compare distances

Each row of `cdist` gives distances from one query to the reference points. A KD-tree returns the distances to the two nearest points and their indices.

```js
import { spatial } from "scipy-typescript";

const points = [[0, 0], [3, 4], [6, 8]];
console.log(spatial.distance.cdist([[0, 0]], points)); // [[0, 5, 10]]
console.log(new spatial.KDTree(points).query([0, 0], 2)); // [[0, 5], [0, 1]]
```

`cdist`, `pdist` and `cdist_topk` accept rank-two NumPy TypeScript arrays and PyTorch TypeScript tensors directly. Slices and transposes use logical coordinates through `get(row, column)`. For packed numeric data, pass `{ data, shape, strides?, offset? }` with strides and offset in elements. The default layout is row-major.

`cdist_topk(queries, points, k, metric, options)` scans the points once and keeps up to `k` nearest matches per query. Each result row is sorted by distance, then by original point index, with undefined distances last.

```js
import { spatial } from "scipy-typescript";

const points = { data: Float32Array.of(0, 0, 3, 4, 6, 8), shape: [3, 2] };
const { indices, distances } = spatial.distance.cdist_topk([[3, 4]], points, 2);
console.log(indices, distances); // [[1, 0]] [[0, 5]]
```

Cosine distance compares directions. Parallel vectors pointing the same way score 0, perpendicular vectors score 1 and opposite vectors score 2.

```js
import { spatial } from "scipy-typescript";

const samples = [[1, 0], [0, 1], [-1, 0]];
const { cdist, pdist } = spatial.distance;
console.log(cdist([[2, 0]], samples, "cosine")); // [[0, 1, 2]]
console.log(pdist(samples, "cosine")); // [1, 2, 1]
```
