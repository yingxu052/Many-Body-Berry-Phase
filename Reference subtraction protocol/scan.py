"""Run and plot clean/disordered Gutzwiller Berry-phase size scans."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil, isfinite
import os
from pathlib import Path
import subprocess
import sys
import time

SCHEMA = 1
RESULT_NAME = "results.jsonl"


def write_atomic(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def key(row):
    return row["L"], row["disorder_width"], row["g_paper"]


def free_point(cache, steps, anchor, workers):
    import numpy as np
    from complex_hopping_braiding import expand_positive_stripes
    from gutzwiller_large import overlap_lu, path_graph, phase_lu, summarize

    edges, (cross, ref) = path_graph(steps)

    def frame(point):
        x, y = point
        data = np.load(cache / f"{x}_{y}.npy")
        if data.ndim == 3:
            return expand_positive_stripes(data, 4*np.pi*x/steps, 4*np.pi*y/steps)
        return data

    def link(edge):
        first, second = map(frame, edge)
        return phase_lu(overlap_lu(second.conj().T, first))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        links = np.array(list(pool.map(link, edges)))
    raw = summarize(links, cross, ref)[:2] / 2
    raw += np.rint(np.asarray(anchor) - raw)
    return [float(raw[0]), float(raw[1]), float(raw[0] - raw[1])]


def configuration(args):
    opts = vars(args)
    return {"schema": SCHEMA, **{name: opts[name] for name in (
        "sizes", "g", "disorder", "disorder_seed", "steps", "samples", "batches",
        "burn", "blocks", "mc_seed", "method", "expansion_order", "tail_samples",
        "phase_branch")}, "alpha": [.17,.29], "t": 1., "t1": 1., "m": -2.,
        "delta_p": .25, "delta_s": .125}


def run_scan(args):
    import fcntl
    import numpy as np
    from gutzwiller_large import prepare, run
    from hard_gutzwiller_mc import compute

    directory = args.out_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "scan_config.json"
    target = directory / RESULT_NAME
    config = configuration(args)
    with (directory / ".scan.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another scan is writing to {directory}") from exc
        if manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise ValueError("This directory has different scan parameters. Use a new --out-dir.")
        else:
            if target.exists():
                raise ValueError("A results file already exists without a matching scan_config.json.")
            write_atomic(manifest, json.dumps(config, indent=2, allow_nan=False) + "\n")

        rows = read_rows(target) if target.exists() else []
        completed = {key(row): row for row in rows}
        expected = {(l,w,g) for l in args.sizes for w in args.disorder for g in args.g}
        if len(completed) != len(rows) or not completed.keys() <= expected or any(
            row["steps"] != args.steps for row in rows
        ):
            raise ValueError("Existing result rows disagree with the scan configuration.")

        for width_index, width in enumerate(args.disorder):
            anchor = args.phase_branch
            for size in args.sizes:
                ready = [completed[size,width,g] for g in args.g if (size,width,g) in completed]
                if len(ready) == len(args.g):
                    anchor = ready[0]["free"][:2]
                    continue
                cache = directory / "cache" / f"L{size}_W{width_index}"
                prepare(size,args.steps,cache,args.workers,complex_hopping=True,
                        disorder=width,disorder_seed=args.disorder_seed)
                free = ready[0]["free"] if ready else free_point(cache,args.steps,anchor,args.workers)
                anchor = free[:2]
                for g in args.g:
                    if (size,width,g) in completed:
                        continue
                    print(f"L={size}, W={width:g}, g={g:g}", flush=True)
                    method = args.method
                    if method == "auto":
                        method = "expansion" if g <= .5 else "occupation"
                    if g == 0:
                        row = dict(L=size,steps=args.steps,alpha=config["alpha"],
                                   disorder_width=width,disorder_seed=args.disorder_seed if width else None,
                                   free=free,projected=free,mc_standard_error=[0.]*3,
                                   gamma=0.,estimator="free BdG",seed=None)
                        method = "free"
                    elif method == "expansion":
                        cutoff = min(size**2, args.expansion_order or ceil(.16*size**2+17))
                        row = run(size,args.steps,args.steps,cache,float(-np.log1p(-g)),
                                  cutoff,args.samples,args.batches,args.mc_seed,args.workers,
                                  phase_branch=anchor,tail_samples=args.tail_samples)
                        row["gamma"] = float(-np.log1p(-g))
                    else:
                        row = compute(cache,args.steps,args.samples,args.batches,args.mc_seed,args.workers,
                                      phase_branch=anchor,sampler="mixture",blocks=args.blocks,
                                      burn=args.burn,balanced=True,auxiliary=True,g_paper=g)
                    row.update(g=g,g_paper=g,method=method)
                    np.testing.assert_allclose(row["free"],free,rtol=0.,atol=2e-8)
                    phase = row["projected"]
                    difference = phase[0] - phase[1] - phase[2]
                    turns = round(difference / 2)
                    if abs(difference - 2*turns) > 2e-8:
                        raise ValueError("Inconsistent phase branches in the computed row.")
                    phase[0] -= 2*turns
                    phase[2] = phase[0] - phase[1]
                    completed[size,width,g] = row
                    write_atomic(target, "".join(json.dumps(completed[k],allow_nan=False)+"\n"
                                                 for k in sorted(completed)))
                    print(f"  theta_top/pi = {row['projected'][2]:.8f}"
                          f" +/- {row['mc_standard_error'][2]:.3g}",flush=True)
        if not args.no_plot:
            from plot_scan import plot_rows
            plot_rows(list(completed.values()),directory / "scan")
    print(f"Data: {target}",flush=True)


def watch(args):
    env = dict(os.environ,GUTZWILLER_SCAN_CHILD="1")
    child = subprocess.Popen([sys.executable,*sys.argv],env=env)
    peak = 0.
    try:
        while child.poll() is None:
            result = subprocess.run(["ps","-o","rss=","-p",str(child.pid)],
                                    capture_output=True,text=True,check=False)
            if result.stdout.strip():
                rss = int(result.stdout.strip())/1024
                peak = max(peak,rss)
                if rss > args.rss_limit_mib:
                    print(f"RSS {rss:.1f} MiB passed the limit. Completed rows are saved.",
                          file=sys.stderr,flush=True)
                    return 2
            time.sleep(.5)
        return child.returncode
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        print(f"Sampled peak RSS: {peak:.1f} MiB",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    scan = sub.add_parser("scan",help="Compute, checkpoint, and plot a size scan")
    scan.add_argument("--out-dir",type=Path,required=True,help="Directory for data, cache and figures")
    scan.add_argument("--sizes",type=int,nargs="+",default=[4,6,8])
    scan.add_argument("--g",type=float,nargs="+",default=[0.,.5,.9,1.],help="Paper convention; 1 is hard projection")
    scan.add_argument("--disorder",type=float,nargs="+",default=[0.,1.],metavar="W")
    scan.add_argument("--disorder-seed",type=int,default=11,help="One disorder realization per L and W")
    scan.add_argument("--steps",type=int,default=32,help="Twist links per closed path; multiple of four")
    scan.add_argument("--samples",type=int,default=256,help="Per chain (occupation) or base per order (expansion)")
    scan.add_argument("--batches",type=int,default=8)
    scan.add_argument("--burn",type=int,help="Discarded Markov proposals per chain; default max(1200,16*L^2)")
    scan.add_argument("--blocks",type=int,default=4,help="Equal blocks per chain for convergence diagnostics")
    scan.add_argument("--mc-seed",type=int,default=131)
    scan.add_argument("--method",choices=("auto","occupation","expansion"),default="auto")
    scan.add_argument("--expansion-order",type=int,help="Highest separately sampled expansion order")
    scan.add_argument("--tail-samples",type=int,default=4,help="Importance samples per batch above the order cutoff")
    scan.add_argument("--phase-branch",type=float,nargs=2,default=[-.65,-.17],metavar=("C_OVER_PI","R_OVER_PI"),
                      help="Free-phase lift for the smallest L, reused independently for each W")
    scan.add_argument("--workers",type=int,default=1,help="Parallel Gaussian frames or overlap workers")
    scan.add_argument("--blas-threads",type=int,default=1)
    scan.add_argument("--rss-limit-mib",type=float,help="Optional RSS polling limit on macOS and Linux")
    scan.add_argument("--no-plot",action="store_true")
    plot = sub.add_parser("plot",help="Replot saved data, optionally selecting sizes, g or W")
    plot.add_argument("--input",type=Path,required=True)
    plot.add_argument("--out",type=Path,required=True,help="Output basename, without .png or .pdf")
    plot.add_argument("--sizes",type=int,nargs="+")
    plot.add_argument("--g",type=float,nargs="+")
    plot.add_argument("--disorder",type=float,nargs="+",metavar="W")
    args = parser.parse_args()
    try:
        if args.command == "plot":
            from plot_scan import plot_rows
            rows = [r for r in read_rows(args.input)
                    if (args.sizes is None or r["L"] in args.sizes)
                    and (args.g is None or r["g_paper"] in args.g)
                    and (args.disorder is None or r["disorder_width"] in args.disorder)]
            plot_rows(rows,args.out)
            return 0
        if (min(args.sizes)<4 or args.steps<8 or args.steps%4 or
            any(not 0<=g<=1 for g in args.g) or any(not isfinite(w) or w<0 for w in args.disorder) or
            min(args.workers,args.blas_threads,args.blocks,args.tail_samples)<1 or
            args.samples<4 or args.samples%2 or args.samples%args.blocks or args.batches<2 or
            min(args.mc_seed,args.disorder_seed)<0 or
            args.burn is not None and args.burn<0 or
            args.expansion_order is not None and args.expansion_order<3 or
            args.rss_limit_mib is not None and (not isfinite(args.rss_limit_mib) or args.rss_limit_mib<=0) or
            not all(map(isfinite,args.phase_branch))):
            parser.error("Invalid size, strength, twist mesh, sampling or resource settings; see scan --help.")
        if args.method=="expansion" and any(g>.5 for g in args.g):
            parser.error("Use --method occupation or auto for g>0.5.")
        for name in ("sizes","g","disorder"):
            setattr(args,name,sorted(set(getattr(args,name))))
        for name in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
            os.environ[name] = str(args.blas_threads)
        if args.rss_limit_mib and os.environ.get("GUTZWILLER_SCAN_CHILD")!="1":
            return watch(args)
        run_scan(args)
    except (OSError,ValueError) as exc:
        parser.exit(2,f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
