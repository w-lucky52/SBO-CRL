"""Efficiency decomposition for V8.0 (member-4 follow-up, read-only on frozen code).

The recorded benchmark gives one speed-up per task. When two machines disagree
(member-4 Windows vs member-3 Linux) a single number cannot say why, so this
script splits the same work into the parts it is made of, on cached features,
single thread, identical split / rank / operators:

  task=projection   native_proj  X @ T.T, float32            (full-width matmul)
                    proj_k       X @ texts.T, float32        (k-width matmul)
  task=cluster      native       X @ T.T, then row L2        (the baseline)
                    api_nocal    model.transform(calibrated=False)
                    api          model.transform()            (as shipped)
                    cal_only     SpectralCalibration.transform on a precomputed matrix
  task=fewshot      native       X @ T.T, minus fit mean, divided by row std
                    api_nocal, api, cal_only  as above

Reporting projection gain (native_proj / proj_k), normalisation overhead
(api_nocal - proj_k) and calibration cost (api - api_nocal) separates "the
compression does less arithmetic" from "the wrapper costs more on this machine",
which is what a machine-dependent speed-up actually needs.

The frozen package is used read-only.
"""
import argparse, csv, json, platform, sys, time
from pathlib import Path

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

_p = argparse.ArgumentParser()
_p.add_argument("--repo", required=True)
_p.add_argument("--clevr", required=True)
_p.add_argument("--cards", required=True)
_p.add_argument("--out", required=True)
_p.add_argument("--repeats", type=int, default=7)
a = _p.parse_args()
sys.path.insert(0, str(Path(a.repo).resolve() / "Clustering & Few-shot"))

from response_selection import calibration_split, load_dataset, cache_hashes, index_sha256
from response_selection.synthesis import SynthesisCandidate

out = Path(a.out)
out.mkdir(exist_ok=True, parents=True)
rows, meta = [], {}
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

with threadpool_limits(limits=1), torch.inference_mode():
    for c in ["color", "shape", "texture", "count", "number", "suits"]:
        data = a.cards if c in ["number", "suits"] else a.clevr
        img, txt, lab, _ = load_dataset(data, c)
        ci, ei, _ = calibration_split(len(img), seed=20261210, fraction=.2)
        T = torch.from_numpy(np.asarray(txt, dtype=np.float32)).contiguous()
        X_all = torch.from_numpy(np.asarray(img, dtype=np.float32)).contiguous()
        C, E = X_all[ci].contiguous(), X_all[ei].contiguous()
        M = len(T)
        model = SynthesisCandidate.fit(C.numpy(), T.numpy())
        k = model.rank
        TK = torch.from_numpy(np.ascontiguousarray(model.texts, dtype=np.float32)).contiguous()
        fitmean = (C @ T.T).mean()
        meta[c] = dict(cache_hashes=cache_hashes(data, c), fit_hash=index_sha256(ci),
                       eval_hash=index_sha256(ei), M=M, k=k)

        for n in [1, 256, len(ei)]:
            X = E[:n]

            def native_cluster():
                Y = X @ T.T
                return Y / torch.norm(Y, p=2, dim=1, keepdim=True)

            def native_fewshot():
                Y = X @ T.T - fitmean
                return Y / torch.std(Y, dim=1, keepdim=True)

            funcs = {
                ("projection", "native_proj"): lambda: X @ T.T,
                ("projection", "proj_k"): lambda: X @ TK.T,
            }
            for task, native in (("cluster", native_cluster), ("fewshot", native_fewshot)):
                z_pre = torch.from_numpy(
                    model.transform(X.numpy(), task=task, calibrated=False)).float()
                op = model.cluster_spectral if task == "cluster" else model.few_spectral
                funcs[(task, "native")] = native
                funcs[(task, "api_nocal")] = (
                    lambda t=task: model.transform(X.numpy(), task=t, calibrated=False))
                funcs[(task, "api")] = lambda t=task: model.transform(X.numpy(), task=t)
                funcs[(task, "cal_only")] = lambda o=op, z=z_pre: o.transform(z.numpy())

            for f in funcs.values():
                assert np.isfinite(np.asarray(f())).all()
                f()
                f()
            keys = list(funcs)
            for i in range(a.repeats):
                order = keys[i % len(keys):] + keys[:i % len(keys)]
                for task, method in order:
                    t0 = time.perf_counter_ns()
                    funcs[(task, method)]()
                    rows.append(dict(criterion=c, M=M, k=k, batch=n, task=task,
                                     method=method, repeat=i,
                                     ms=(time.perf_counter_ns() - t0) / 1e6))
        print(c, "done", flush=True)
        with (out / "components.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

(out / "components_meta.json").write_text(json.dumps({
    "conditions": meta,
    "versions": {"python": sys.version, "numpy": np.__version__,
                 "torch": torch.__version__, "sklearn": sklearn.__version__,
                 "platform": platform.platform()},
    "protocol": {"seed": 20261210, "fraction": .2, "tau": .97, "alpha": .25,
                 "threads": 1, "repeats": a.repeats, "batch_sizes": [1, 256, "all"]},
    "note": "read-only use of the frozen package; api* rows are the shipped path, "
            "native rows the full-width baseline, cal_only isolates SpectralCalibration.transform"},
    indent=2))
print("written to", out)
