"""Run the rotating-buffer study's jobs over several GPUs: one queue, each GPU takes the next
job when its last one ends (longest jobs first). Each job runs with HIP_VISIBLE_DEVICES set to
its GPU and logs to <logs>/<name>.log.

    python rot_jobs.py --gpus 0,1,2,3,4,5,6,7 --only read,copy
"""

import argparse
import os
import queue
import subprocess
import threading
import time

L = 256 * 2**20


def skinny_k(M, N, d_bytes):
    return max(256, int(round((d_bytes / 2 - M * N) / (N + M) / 128)) * 128)


def square_k(M, d_bytes):
    return int(round((d_bytes / 2 - M * M) / (2 * M) / 128)) * 128


def jobs():
    J = []  # (group, name, estimated minutes, command)
    for d, est in ((32, 40), (64, 32), (100, 32), (128, 32), (192, 32), (256, 32), (320, 32), (512, 12), (1024, 14)):
        J.append(("read", f"read_d{d}", est, f"python rot_read.py --kind read --d-mib {d} --out results/rotating/read"))
    J.append(("copy", "copy_d100", 32, "python rot_read.py --kind copy --d-mib 100 --r 1,1.5,2,2.5,3,3.5,4,5,6 "
                                       "--repeats 2 --out results/rotating/copy"))
    J.append(("copy", "copy_d320", 25, "python rot_read.py --kind copy --d-mib 320 --r 1,1.25,1.5,1.75,2,2.5,3,4 "
                                       "--repeats 2 --out results/rotating/copy"))
    J.append(("copy", "write_d100", 8, "python rot_read.py --kind write --d-mib 100 --r 1,1.5,2,2.5,3,3.5,4,5,6 "
                                       "--repeats 2 --out results/rotating/copy"))
    J.append(("copy", "write_d320", 7, "python rot_read.py --kind write --d-mib 320 --r 1,1.25,1.5,1.75,2,2.5,3,4 "
                                       "--repeats 2 --out results/rotating/copy"))
    sk = "python rot_gemm.py --kernel skinny"
    J.append(("gemm_k", "skinny_k_a", 20, f"{sk} --k 256,512,1024,1536 --out results/rotating/skinny --tag _a"))
    J.append(("gemm_k", "skinny_k_b", 25, f"{sk} --k 2048,3072,4096,8192 --out results/rotating/skinny --tag _b"))
    hints9 = ",".join(f"{l}/{s}" for l in ("none", ".cg", ".cv") for s in ("none", ".cs", ".wt"))
    for k in (1024, 2048, 4096):
        J.append(("gemm_k", f"skinny_hints_k{k}", 25, f"{sk} --k {k} --hints {hints9} --repeats 2 "
                                                       f"--out results/rotating/skinny_hints --tag _k{k}"))
    sq = "python rot_gemm.py --kernel square"
    J.append(("gemm_k", "square_k_a", 15, f"{sq} --k 1024,4096,8192,12288 --out results/rotating/square --tag _a"))
    J.append(("gemm_k", "square_k_b", 20, f"{sq} --k 16384,32768 --out results/rotating/square --tag _b"))
    for k in (6144, 14336, 30720):
        J.append(("gemm_k", f"square_hints_k{k}", 15, f"{sq} --k {k} --hints {hints9} --repeats 2 "
                                                       f"--out results/rotating/square_hints --tag _k{k}"))
    for M in (16, 64, 256):
        for N in (32768, 65536, 131072):
            ks = sorted({skinny_k(M, N, f * L) for f in (0.5, 1, 2)})
            J.append(("gemm_mn", f"skinny_m{M}_n{N}", 6, f"{sk} --m {M} --n {N} --k {','.join(map(str, ks))} "
                                                          f"--repeats 2 --out results/rotating/skinny_mn"))
    for M, fs in ((2048, (0.5, 1, 2)), (4096, (0.5, 1, 2)), (8192, (1, 2, 3))):
        ks = [square_k(M, f * L) for f in fs]
        J.append(("gemm_mn", f"square_m{M}", 12, f"{sq} --m {M} --n {M} --k {','.join(map(str, ks))} "
                                                  f"--repeats 2 --out results/rotating/square_mn"))
    for name, only in (("pmc_a", "0-12"), ("pmc_b", "13-25"), ("pmc_c", "26-39"), ("pmc_d", "40-49")):
        lo, hi = map(int, only.split("-"))
        J.append(("pmc", name, 20, f"python rot_pmc.py --out results/rotating/pmc --only "
                                   f"{','.join(map(str, range(lo, hi + 1)))}"))
    for cfg in ("read100", "read32", "skinny", "square"):
        J.append(("init", f"init_{cfg}", 8, f"python rot_init.py --configs {cfg} --out results/rotating/init"))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--only", default=None, help="comma list of groups")
    ap.add_argument("--logs", default="results/rotating/logs")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    J = [j for j in jobs() if a.only is None or j[0] in a.only.split(",")]
    J.sort(key=lambda j: -j[2])
    if a.list:
        for j in J:
            print(j)
        return
    os.makedirs(a.logs, exist_ok=True)
    q = queue.Queue()
    for j in J:
        q.put(j)
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                group, name, est, cmd = q.get_nowait()
            except queue.Empty:
                return
            env = dict(os.environ, HIP_VISIBLE_DEVICES=gpu)
            t0 = time.time()
            with open(os.path.join(a.logs, name + ".log"), "w") as log:
                rc = subprocess.run(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            with lock:
                print(f"{time.strftime('%H:%M:%S')} gpu{gpu} {name}: rc={rc} {(time.time() - t0) / 60:.1f} min "
                      f"(est {est})", flush=True)

    ts = [threading.Thread(target=worker, args=(g,)) for g in a.gpus.split(",")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print("all done", flush=True)


if __name__ == "__main__":
    main()
