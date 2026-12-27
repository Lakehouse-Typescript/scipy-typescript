"""Generate independent SciPy results from deterministic double-precision inputs."""
import io
import json
import sys
import numpy as np
import scipy
from scipy import (
    cluster, constants, differentiate, fft, integrate, interpolate, linalg,
    ndimage, optimize, signal, sparse, spatial, special, stats
)


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, complex):
        return {"re": value.real, "im": value.imag}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def make_case(seed):
    rng = np.random.default_rng(seed)
    n = 9 + seed % 11
    m = 3 + seed % 5
    x = np.cumsum(rng.uniform(0.1, 1.8, n))
    y = rng.normal(size=n)
    z = rng.normal(size=n)
    t = np.linspace(x[0], x[-1], 13)
    a = rng.normal(size=(m, m)) + np.eye(m)
    b = rng.normal(size=m)
    p = a.T @ a + np.eye(m)
    data = rng.normal(size=(n, m))
    image = rng.normal(size=(5, 6))
    kernel = rng.normal(size=(2 + seed % 2, 3))
    u = rng.uniform(0.05, 0.95)
    shape = rng.uniform(0.3, 40)
    rate = rng.uniform(0.1, 2.0)
    time = np.linspace(0, 3, 11)
    query = rng.normal(size=m)
    mode = ["reflect", "constant", "mirror", "wrap", "nearest"][seed % 5]
    inputs = dict(x=x, y=y, z=z, t=t, a=a, b=b, p=p, data=data, image=image,
                  kernel=kernel, u=u, shape=shape, rate=rate, time=time, query=query, mode=mode)
    out = {}
    out["linalg.expm"] = linalg.expm(a)
    out["linalg.solve"] = linalg.solve(a, b)
    out["linalg.det"] = linalg.det(a)
    out["linalg.inv"] = linalg.inv(a)
    out["linalg.cholesky"] = linalg.cholesky(p)
    out["linalg.eigvalsh"] = linalg.eigvalsh(p)
    out["linalg.svdvals"] = linalg.svdvals(data)
    out["linalg.pinv"] = linalg.pinv(data)
    out["linalg.lstsq"] = linalg.lstsq(data, y)[0]
    out["linalg.qr"] = np.abs(linalg.qr(data, mode="economic")[1])
    out["linalg.norm"] = linalg.norm(data, 2)
    out["sparse.solve"] = sparse.linalg.spsolve(sparse.csr_matrix(p), b)
    out["sparse.cg"] = sparse.linalg.cg(p, b, rtol=1e-11)[0]
    out["sparse.gram"] = (sparse.csr_matrix(data).T @ sparse.csr_matrix(data)).toarray()
    out["special.gamma"] = special.gamma(shape)
    out["special.gammaln"] = special.gammaln(shape)
    out["special.digamma"] = special.digamma(-shape)
    out["special.betainc"] = special.betainc(shape, 15, u)
    out["special.betaincc"] = special.betaincc(shape, 15, u)
    out["special.betaln"] = special.betaln(shape, shape + 3)
    out["special.gammainc"] = special.gammainc(shape, 30*u)
    out["special.gammaincc"] = special.gammaincc(shape, 30*u)
    out["special.log_ndtr"] = special.log_ndtr(-shape)
    out["special.ndtri_exp"] = special.ndtri_exp(-shape*shape)
    out["special.erfcx"] = special.erfcx(shape)
    out["special.softmax"] = special.softmax(30*y)
    for name, params in [("norm", []), ("t", [shape]), ("chi2", [shape]),
                         ("gamma", [shape]), ("beta", [shape, rate]), ("f", [shape, 12])]:
        dist = getattr(stats, name)(*params)
        v = dist.ppf(u)
        out[f"stats.{name}"] = [v, dist.pdf(rate), dist.sf(rate), dist.cdf(rate)]
    out["stats.binom"] = [stats.binom.pmf(5, n, u), stats.binom.cdf(5, n, u), stats.binom.ppf(u, n, 0.65)]
    out["stats.poisson"] = [stats.poisson.pmf(5, shape), stats.poisson.cdf(5, shape), stats.poisson.ppf(u, shape)]
    out["stats.describe"] = stats.describe(y, bias=False)._asdict()
    out["stats.entropy"] = stats.entropy(np.abs(y), np.abs(z))
    out["stats.linregress"] = stats.linregress(x, y)._asdict()
    out["stats.pearsonr"] = tuple(stats.pearsonr(y, z))
    out["stats.spearmanr"] = tuple(stats.spearmanr(np.round(y), z))
    out["stats.ttest_ind"] = tuple(stats.ttest_ind(y, z, equal_var=False))
    out["stats.ttest_rel"] = tuple(stats.ttest_rel(y, z))
    out["stats.f_oneway"] = tuple(stats.f_oneway(x, y, z))
    out["stats.mannwhitneyu"] = tuple(stats.mannwhitneyu(y[:4], z[:5]))
    out["stats.mannwhitneyu.ties"] = tuple(stats.mannwhitneyu(np.round(y), np.round(z), alternative="greater"))
    out["stats.kde"] = stats.gaussian_kde(y)(z)
    out["integrate.trapezoid"] = integrate.trapezoid(y, x=x)
    out["integrate.simpson"] = integrate.simpson(y, x=x)
    out["integrate.cumulative_simpson"] = integrate.cumulative_simpson(y, x=x, initial=0)
    out["integrate.quad"] = integrate.quad(lambda q: np.cos(rate*q*q), 0, 4, epsabs=1e-12, epsrel=1e-12)[0]
    out["integrate.solve_ivp"] = integrate.solve_ivp(lambda t, s: [s[1], -rate*s[0]-0.15*s[1]],
        [0, 3], [1, 0], t_eval=time, rtol=1e-11, atol=1e-13).y
    out["differentiate.derivative"] = differentiate.derivative(np.sin, rate).df
    out["optimize.assignment"] = optimize.linear_sum_assignment(data, maximize=bool(seed % 2))
    out["optimize.brentq"] = optimize.brentq(lambda q: q**3 + rate*q - 3, 0, 3)
    out["optimize.minimize_scalar"] = optimize.minimize_scalar(lambda q: (q-rate)**2 + q**4,
        bounds=(0, 4), method="bounded", options={"xatol": 1e-10}).x
    out["optimize.lstsq"] = optimize.least_squares(lambda q: data @ q-y, np.zeros(m), jac=lambda q: data).x
    for name in ["CubicSpline", "PchipInterpolator", "Akima1DInterpolator"]:
        curve = getattr(interpolate, name)(x, y)
        out[f"interpolate.{name}"] = [curve(t), curve(t, 1), curve.integrate(x[0], x[-1])]
    out["interpolate.natural"] = interpolate.CubicSpline(x, y, bc_type="natural")(t)
    out["interpolate.interp1d"] = interpolate.interp1d(x, y)(t)
    out["fft.fft"] = fft.fft(y+1j*z, norm="ortho")
    out["fft.rfft"] = fft.rfft(y)
    out["fft.fft2"] = fft.fft2(image)
    out["fft.dct"] = fft.dct(y, norm="ortho")
    out["fft.dst"] = fft.dst(y)
    out["signal.fftconvolve"] = signal.fftconvolve(y, z[:5], mode="same")
    out["signal.correlate"] = signal.correlate(y, z[:4], mode="valid")
    out["signal.savgol_filter"] = signal.savgol_filter(y, 5, 3, deriv=1, delta=0.7)
    out["signal.find_peaks"] = signal.find_peaks(y, height=(None, None), prominence=0, width=0)
    out["signal.welch"] = signal.welch(y, fs=20, nperseg=7, nfft=11, noverlap=3)
    out["signal.periodogram"] = signal.periodogram(y, fs=5)
    ba = signal.butter(3, u)
    out["signal.butter"] = ba
    out["signal.lfilter"] = signal.lfilter(*ba, y)
    out["signal.filtfilt"] = signal.filtfilt(*ba, y, padlen=5)
    out["signal.firwin"] = signal.firwin(9, u)
    for metric in ["euclidean", "cosine", "cityblock", "correlation", "canberra"]:
        out[f"spatial.{metric}"] = spatial.distance.pdist(data, metric)
    out["spatial.KDTree"] = spatial.KDTree(data).query(query, 3)
    out["spatial.hull"] = spatial.ConvexHull(data[:, :2]).volume
    for name in ["ward", "single", "complete", "average", "weighted", "median", "centroid"]:
        out[f"cluster.{name}"] = cluster.hierarchy.linkage(data, name)
    codes, distances = cluster.vq.vq(data, data[:3])
    # BLAS can leave a roundoff-sized squared distance for identical points.
    out["cluster.vq_squared"] = [codes, distances**2]
    out["cluster.vq_distances"] = spatial.distance.cdist(data, data[:3])[np.arange(n), codes]
    out["cluster.whiten"] = cluster.vq.whiten(data)
    out["ndimage.gaussian_filter"] = ndimage.gaussian_filter(image, [rate, 1], mode=mode)
    out["ndimage.median_filter"] = ndimage.median_filter(image, [2, 3], mode=mode)
    out["ndimage.convolve"] = ndimage.convolve(image, kernel, mode=mode)
    out["ndimage.sobel"] = ndimage.sobel(image, mode=mode)
    out["ndimage.label"] = ndimage.label(image>0)
    out["ndimage.binary_dilation"] = ndimage.binary_dilation(image>0).astype(int)
    buf = io.BytesIO()
    scipy.io.mmwrite(buf, sparse.csr_matrix(p))
    inputs["market"] = buf.getvalue().decode()
    out["io.mmread"] = p
    out["constants.energy"] = constants.h*constants.c/(rate*1e-9)
    return dict(seed=seed, inputs=inputs, expected=out)


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    if seeds < 1:
        raise ValueError("Use a positive seed count")
    payload = dict(scipy=scipy.__version__, numpy=np.__version__, cases=[make_case(i) for i in range(seeds)])
    json.dump(payload, sys.stdout, default=encode, allow_nan=False, separators=(",", ":"))
    print()
