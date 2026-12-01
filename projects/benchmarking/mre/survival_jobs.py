"""Run the survival-curve study over some GPUs. Jobs carry a slot 0-7; slot s runs on
gpus[s % len(gpus)], so each curve's processes stay on one GPU (GPUs differ) and the headline
replicate (slot 1) lands on a second GPU whenever there are two. One fresh process per repeat
(placement differs between allocations). When a GPU has finished its own list it takes jobs from
the shared queue (the GEMM placement reruns).

    python survival_jobs.py --gpus 4,5          # everything (~22 min on 2 GPUs)
    python survival_jobs.py --gpus 4 --only head,bridge
    python survival_jobs.py --list
"""

import argparse
import os
import queue
import subprocess
import threading
import time

OUT = "results/mi355x/survival"
KIND_GAPS = "192,240,256,264,272,280,288,304,320,352,384,448,512,640"
XCHECK_W = "0,32,64,72,80,96,112,128"


def surv(tag, r, n, reuse="1", kind="read", gaps=None):
    g = f" --gaps {gaps}" if gaps else ""
    return f"python cache_survival.py --r-mib {r} --sets {n} --reuse {reuse} --kind {kind}{g} --out {OUT}/runs --tag {tag}"


def jobs():
    """(group, name, slot or None for the shared queue, command)"""
    J = []
    for p in range(5):
        J.append(("head", f"head_p{p}", 0, surv(f"head_r64_n2_p{p}", 64, 2, "1,2,3")))
    for p in range(2):
        J.append(("head", f"head_g1_p{p}", 1, surv(f"headrep_r64_n2_p{p}", 64, 2, "1,2,3")))
    for p in range(3):
        J.append(("xcheck", f"xcheck_p{p}", 1, f"python rot_wpressure.py --r-mib 64 --sets 2 --kinds read --ctrl-w '' "
                                               f"--w {XCHECK_W} --repeats 1 --out {OUT}/xcheck/p{p}"))
    for gpu, (r, n) in zip((2, 3, 4, 5, 6), ((32, 2), (128, 2), (16, 2), (64, 3), (64, 4))):
        for p in range(3):
            J.append(("collapse", f"r{r}_n{n}_p{p}", gpu, surv(f"r{r}_n{n}_p{p}", r, n)))
    for kind in ("write", "write_cs"):
        for p in range(3):
            J.append(("kind", f"{kind}_p{p}", 7, surv(f"{kind}_r64_n2_p{p}", 64, 2, "1", kind, KIND_GAPS)))
    gemm = "python rot_gemm.py --repeats 1 --warmup 0.5 --seconds 1"
    cases = [("skinny_k256", "--kernel skinny --k 256 --sets 7,8,9,10"),
             ("skinny_k512", "--kernel skinny --k 512 --sets 4,5,6"),
             ("square_k1024", "--kernel square --k 1024 --sets 6,7,8,9"),
             ("square2048_k15360", "--kernel square --m 2048 --n 2048 --k 15360 --sets 3,4,5"),
             ("aiter256x128_k8192", "--kernel skinny --m 4096 --n 4096 --k 8192 --tile 256x128 --sets 3,4,5")]
    for name, args in cases:
        for p in range(5):
            J.append(("bridge", f"{name}_p{p}", None,
                      f"ROT_NOTRACE=1 {gemm} {args} --out {OUT}/bridge --tag _{name}_p{p}"))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--only", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--logs", default=f"{OUT}/logs")
    a = ap.parse_args()
    J = [j for j in jobs() if a.only is None or j[0] in a.only.split(",")]
    if a.list:
        for j in J:
            print(j)
        return
    os.makedirs(a.logs, exist_ok=True)
    gpus = [int(g) for g in a.gpus.split(",")]
    pinned = {g: [j for j in J if j[2] is not None and gpus[j[2] % len(gpus)] == g] for g in gpus}
    shared = queue.Queue()
    for j in J:
        if j[2] is None:
            shared.put(j)
    lock = threading.Lock()
    t0 = time.time()

    def run(gpu, j):
        with lock:
            print(f"[{time.time() - t0:6.0f}s] GPU {gpu}: {j[1]}", flush=True)
        with open(os.path.join(a.logs, j[1] + ".log"), "w") as log:
            rc = subprocess.run(j[3], shell=True, env=dict(os.environ, HIP_VISIBLE_DEVICES=str(gpu)),
                                stdout=log, stderr=subprocess.STDOUT).returncode
        if rc:
            with lock:
                print(f"  {j[1]} FAILED ({rc})", flush=True)

    def worker(gpu):
        for j in pinned[gpu]:
            run(gpu, j)
        while True:
            try:
                j = shared.get_nowait()
            except queue.Empty:
                return
            run(gpu, j)

    th = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in th:
        t.start()
    for t in th:
        t.join()
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
