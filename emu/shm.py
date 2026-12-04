"""Shared state between the orchestrator and the worker processes (numpy memmaps)."""
import os, json
import numpy as np
SHM = os.environ.get("RAPP_SHM", "/dev/shm/rapp_emu")


def spec():
    return json.load(open(os.path.join(SHM, "spec.json")))


def create(T, K, L, N, MAXREP, LINC, VALID):
    os.makedirs(SHM, exist_ok=True)
    sp = dict(CTRL=("i4", [4]), W=("f8", [T, K]), RATE=("f8", [T]), SENT=("i8", [T]), RECV=("i8", [T]),
              BFDUP=("i1", [2, L]), PTX=("i8", [2 * L]), PRX=("i8", [2 * L]),
              BGRATE=("f8", [N, N]), BGSENT=("i8", [N]), BGRECV=("i8", [N]),
              SLOT=("i4", [MAXREP, 5]), SERVED=("i8", [MAXREP]),
              LINC=("i1", [T, K, L]), VALID=("i1", [T, K]))
    json.dump(sp, open(os.path.join(SHM, "spec.json"), "w"))
    A = {}
    for k, (dt, shp) in sp.items():
        A[k] = np.lib.format.open_memmap(os.path.join(SHM, k + ".npy"), mode="w+", dtype=dt, shape=tuple(shp))
        A[k][...] = 0
    A["BFDUP"][...] = 1
    A["LINC"][...] = LINC; A["VALID"][...] = VALID
    return A


def open_all():
    return {k: np.load(os.path.join(SHM, k + ".npy"), mmap_mode="r+") for k in spec()}
