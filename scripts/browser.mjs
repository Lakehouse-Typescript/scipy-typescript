import { createServer } from "node:http";
import { execFile } from "node:child_process";
import { once } from "node:events";
import { promisify } from "node:util";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import assert from "node:assert/strict";

const html = `<!doctype html><meta charset=utf-8><body>
<script type="importmap">{"imports":{"scipy-typescript":"/dist/index.js"}}</script>
<script type="module">
import {integrate,fft,signal as filters,sparse,io,stats,constants} from 'scipy-typescript'
import '/examples/fit.mjs'
import '/examples/spectrum.mjs'
const signal=Float64Array.from({length:257},(_,i)=>Math.sin(i))
const back=fft.irfft(fft.rfft(signal),signal.length)
if(!back.every((v,i)=>Math.abs(v-signal[i])<1e-11))throw Error("FFT")
const taps=[2.5e-201,2.5e-201], feedback=[1e-200,-5e-201]
if(filters.freqz(taps,feedback,{worN:1})[1][0].re!==1)throw Error("Filter response")
if(filters.lfilter_zi(taps,feedback)[0]!==0.75)throw Error("Filter state")
const a=io.mmread(io.mmwrite(sparse.diags([[1],[4],[1]],[-1,0,1],[4,4])))
const [x,info]=sparse.linalg.cg(a,[1,2,3,4])
if(info||a.matvec(x).some((v,i)=>Math.abs(v-i-1)>1e-10))throw Error("Sparse solve")
const ode=integrate.solve_ivp((t,[x])=>[-x],[0,1],[1],{rtol:1e-9,atol:1e-11})
if(!ode.success||Math.abs(ode.y[0].at(-1)-1/Math.E)>1e-8)throw Error("RK45")
if(!(stats.norm.logcdf(-20)<-200&&constants.c===299792458))throw Error("Reference values")
document.body.dataset.status="passed"
</script>`;
const server = createServer(async (req, res) => {
  const path = req.url;
  if (path === "/") {
    res.writeHead(200, { "Content-Type": "text/html" }).end(html);
    return;
  }
  if (
    /^\/(dist\/(?:[a-z0-9-]+\/)*[a-z0-9-]+\.js|examples\/(fit|spectrum)\.mjs)$/.test(
      path,
    )
  ) {
    try {
      const file = await readFile(new URL(".." + path, import.meta.url));
      res.writeHead(200, { "Content-Type": "text/javascript" }).end(file);
      return;
    } catch {}
  }
  res.writeHead(404).end();
});
const profile = await mkdtemp(join(tmpdir(), "scipy-browser-"));
try {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const { stdout } = await promisify(execFile)(
    process.env.CHROME ?? "google-chrome",
    [
      "--headless",
      "--disable-background-networking",
      "--disable-default-apps",
      "--no-first-run",
      "--disable-gpu",
      "--user-data-dir=" + profile,
      "--dump-dom",
      "http://127.0.0.1:" + server.address().port + "/",
    ],
    { timeout: 30000 },
  );
  assert.match(stdout, /<body data-status="passed">/);
  console.log(
    "Browser examples, FFT, filters, sparse solve, ODE, statistics and constants passed",
  );
} finally {
  server.close();
  await rm(profile, {
    recursive: true,
    force: true,
    maxRetries: 5,
    retryDelay: 100,
  });
}
