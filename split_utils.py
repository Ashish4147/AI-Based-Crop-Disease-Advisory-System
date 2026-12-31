"""
split_utils.py - leakage-safe grouping + group-level splitting helpers.

Used by prepare_split.py. Pure functions, no file writes.
Dependencies: numpy, Pillow, imagehash.
"""
from __future__ import annotations

import datetime as dt
import random
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------
# Union-Find (used to merge exact / near-duplicate / timestamp groups)
# --------------------------------------------------------------------------
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # keep the smaller index as root -> deterministic group ids
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


# --------------------------------------------------------------------------
# 1. Phone-timestamp grouping (same-session photos of the same leaf)
# --------------------------------------------------------------------------
# Matches e.g. 20231006_164208.jpg, 20231006_165551(0).jpg, IMG_20231006_164208.jpg,
# PXL_20231006_164208123.jpg  (6-digit time optionally followed by <=3 ms digits)
_TS_RE = re.compile(r"(?<!\d)(\d{8})_(\d{6})\d{0,3}(?!\d)")


def parse_phone_timestamp(filename: str) -> dt.datetime | None:
    """Return the datetime encoded in a phone-camera filename, else None.
    Rejects impossible dates/times and implausible years (so a random
    8digit_6digit number is not mistaken for a timestamp)."""
    m = _TS_RE.search(filename)
    if not m:
        return None
    try:
        t = dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        return None
    if not (2005 <= t.year <= dt.datetime.now().year + 1):
        return None
    return t


def timestamp_groups(items: Sequence[Tuple[str, str]], max_gap_seconds: int = 60
                     ) -> List[List[int]]:
    """items = [(filename, class_name), ...].
    Chain (single-linkage) images of the SAME class whose timestamps are
    <= max_gap_seconds apart from the previous image in time order.
    Returns a list of groups (lists of item indices) with >= 2 members."""
    by_class: Dict[str, List[Tuple[dt.datetime, int]]] = defaultdict(list)
    for idx, (fname, cls) in enumerate(items):
        t = parse_phone_timestamp(fname)
        if t is not None:
            by_class[cls].append((t, idx))
    groups: List[List[int]] = []
    for cls, lst in by_class.items():
        lst.sort(key=lambda x: (x[0], x[1]))
        cur = [lst[0][1]]
        for (t_prev, _), (t, idx) in zip(lst, lst[1:]):
            if (t - t_prev).total_seconds() <= max_gap_seconds:
                cur.append(idx)
            else:
                if len(cur) > 1:
                    groups.append(cur)
                cur = [idx]
        if len(cur) > 1:
            groups.append(cur)
    return groups


# --------------------------------------------------------------------------
# 2. Rotation/flip-aware perceptual-hash near-duplicate search
# --------------------------------------------------------------------------
_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def popcount64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64, copy=False)
    m = np.uint64(0xFFFF)
    return (_POP16[(x & m).astype(np.intp)]
            + _POP16[((x >> np.uint64(16)) & m).astype(np.intp)]
            + _POP16[((x >> np.uint64(32)) & m).astype(np.intp)]
            + _POP16[((x >> np.uint64(48)) & m).astype(np.intp)])


def phash_8_orientations(path: str, hash_size: int = 8, draft: int = 256) -> np.ndarray:
    """64-bit pHash of the 8 orientations (4 rotations x optional mirror).
    Element 0 is the image as stored (no transform). Returns uint64[8].
    JPEG draft mode is used to decode quickly (all images treated the same)."""
    import imagehash
    from PIL import Image
    with Image.open(path) as im:
        try:
            im.draft("L", (draft, draft))
        except Exception:
            pass
        im = im.convert("L")
        im.load()
        T = Image.Transpose
        variants = [
            im,
            im.transpose(T.ROTATE_90), im.transpose(T.ROTATE_180), im.transpose(T.ROTATE_270),
            im.transpose(T.FLIP_LEFT_RIGHT),
            im.transpose(T.FLIP_LEFT_RIGHT).transpose(T.ROTATE_90),
            im.transpose(T.FLIP_LEFT_RIGHT).transpose(T.ROTATE_180),
            im.transpose(T.FLIP_LEFT_RIGHT).transpose(T.ROTATE_270),
        ]
        out = np.zeros(8, dtype=np.uint64)
        for k, v in enumerate(variants):
            bits = imagehash.phash(v, hash_size=hash_size).hash.flatten()
            val = 0
            for b in bits:
                val = (val << 1) | int(b)
            out[k] = np.uint64(val)
        return out


# 64 bits split into 6 blocks. Hamming distance <= 5 means at most 5 differing
# bits spread over 6 blocks, so at least one block is IDENTICAL (pigeonhole).
_BLOCKS = [(0, 11), (11, 11), (22, 11), (33, 11), (44, 10), (54, 10)]


def near_duplicate_pairs(H: np.ndarray, max_dist: int = 5) -> List[Tuple[int, int, int]]:
    """H: uint64 array shape (N, 8) from phash_8_orientations.
    Returns (i, j, d) with i < j where
        d = min over orientations o of hamming(H[i,0], H[j,o]) <= max_dist.
    Exact (no missed pairs) thanks to multi-index hashing with 6 blocks
    (valid for max_dist <= 5)."""
    assert max_dist <= 5, "6-block index is only exact for max_dist <= 5"
    n = H.shape[0]
    flat = H.reshape(-1)                      # entry e -> image e // 8
    owner = np.repeat(np.arange(n), 8)
    h0 = H[:, 0]
    best: Dict[Tuple[int, int], int] = {}
    for shift, width in _BLOCKS:
        mask = np.uint64((1 << width) - 1)
        keys = (flat >> np.uint64(shift)) & mask
        order = np.argsort(keys, kind="stable")
        skeys = keys[order]
        qkeys = (h0 >> np.uint64(shift)) & mask
        lo = np.searchsorted(skeys, qkeys, side="left")
        hi = np.searchsorted(skeys, qkeys, side="right")
        for i in range(n):
            if hi[i] == lo[i]:
                continue
            cand = order[lo[i]:hi[i]]
            cj = owner[cand]
            sel = cj != i
            if not sel.any():
                continue
            cand, cj = cand[sel], cj[sel]
            d = popcount64(flat[cand] ^ h0[i])
            ok = d <= max_dist
            for j, dd in zip(cj[ok].tolist(), d[ok].tolist()):
                a, b = (i, j) if i < j else (j, i)
                if best.get((a, b), 99) > dd:
                    best[(a, b)] = dd
    return sorted((a, b, d) for (a, b), d in best.items())


# --------------------------------------------------------------------------
# 3. Deterministic group-level stratified split
# --------------------------------------------------------------------------
def split_groups(groups: Dict[str, dict], holdout_frac: float, seed: int, tag: str
                 ) -> Dict[str, str]:
    """groups: {group_id: {"size": int, "stratum": str}}.
    Assigns every group to 'a' (kept, e.g. train pool) or 'b' (held out, e.g.
    validation) so that, inside each stratum, 'b' holds ~holdout_frac of the
    IMAGES. Groups are never split. Deterministic for a given (seed, tag).
    A stratum with a single group goes to 'a'."""
    by_stratum: Dict[str, List[str]] = defaultdict(list)
    for gid, g in groups.items():
        by_stratum[g["stratum"]].append(gid)
    assign: Dict[str, str] = {}
    for stratum in sorted(by_stratum):
        gids = sorted(by_stratum[stratum])
        rng = random.Random(f"{seed}|{tag}|{stratum}")
        rng.shuffle(gids)
        if len(gids) < 2:
            for g in gids:
                assign[g] = "a"
            continue
        total = sum(groups[g]["size"] for g in gids)
        target = holdout_frac * total
        got = 0
        for g in gids:
            s = groups[g]["size"]
            # take the group into 'b' if that gets us closer to the target
            if abs(got + s - target) < abs(got - target):
                assign[g] = "b"
                got += s
            else:
                assign[g] = "a"
        # guarantee at least one group on each side
        if all(assign[g] == "a" for g in gids):
            assign[gids[-1]] = "b"
        elif all(assign[g] == "b" for g in gids):
            assign[gids[0]] = "a"
    return assign
