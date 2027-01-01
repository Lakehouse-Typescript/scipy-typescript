# Numerical verification

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [Features](../FEATURES.md) · [Guide](../GUIDE.md)

The recorded fixtures use SciPy 1.18.1 and NumPy 2.5.5. From the source checkout, run `npm ci` followed by `npm run test:parity` to compare TypeScript results with two deterministic datasets. The fixtures run with Node.js alone.

## Live comparison

Create a Python environment in the source checkout and run the generator and comparator together.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install 'scipy>=1.18' 'numpy>=2'
PYTHON=.venv/bin/python CASES=100 npm run test:live
```

`PYTHON` selects the interpreter. The runner also looks for `.venv/bin/python` and then `python3`. `CASES` defaults to 100. A 1,000-seed run exercises 100,000 comparisons. The runner reads dense and sparse Matrix Market text written by TypeScript with SciPy and checks every entry. It also reads SciPy-generated sparse data with TypeScript.

Each seed creates 100 comparisons spanning all 15 modules. The checker verifies array lengths, object keys, numerical finiteness and individual values. For an expected value `v`, the default error allowance is `1e-9 * (1 + abs(v))`. The allowance for nonzero special-function values, physical constants and distribution checks is `1e-9 * abs(v)`. This keeps small probabilities meaningful.

| Iterative comparison | Multiplier for `1 + abs(v)` |
| --- | ---: |
| Scalar minimizer | 5e-8 |
| Least-squares parameters | 1e-7 |
| Numerical derivative | 1e-8 |

The comparison uses absolute QR entries to account for column sign choices. Vector quantization checks labels and squared distances against `scipy.cluster.vq.vq` and distances against `scipy.spatial.distance.cdist`. The direct distance calculation preserves zero for identical vectors even when a matrix-product formula rounds the squared distance slightly above zero.

## Reproduction

```sh
npm run build
mkdir -p .local-tmp
.venv/bin/python reference/generate.py 1000 > .local-tmp/large.json
node reference/compare.mjs .local-tmp/large.json
npm run test:stress
```

To refresh the small fixture, run `.venv/bin/python reference/generate.py 2 > reference/cases.json`. Run `.venv/bin/python reference/constants.py` followed by `npm run format` to refresh the numerical constants.

The stress suite checks reconstruction and orthogonality on 1,600 repeated-row matrices, compares 250 nearest-neighbor queries with exhaustive search and checks the residual of a tridiagonal sparse system. These checks characterize the exercised inputs, methods and options.
