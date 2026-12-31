import os, tempfile, random
import numpy as np
from PIL import Image, ImageEnhance
import split_utils as su

rng = np.random.default_rng(0)
tmp = tempfile.mkdtemp()

def base_img(seed):
    r = np.random.default_rng(seed)
    small = (r.random((8, 8, 3)) * 255).astype("uint8")
    return Image.fromarray(small).resize((256, 256), Image.BICUBIC)

paths, names = [], []
def save(img, name):
    p = os.path.join(tmp, name); img.save(p, quality=92); paths.append(p); names.append(name)

# 20 distinct base images
bases = [base_img(s) for s in range(20)]
for i, b in enumerate(bases):
    save(b, f"orig_{i}.jpg")
# derived copies of image 0..4 : rotated, mirrored, brightness tweak, rot+mirror
save(bases[0].transpose(Image.Transpose.ROTATE_90), "aug_rot90_of_0.jpg")
save(bases[1].transpose(Image.Transpose.FLIP_LEFT_RIGHT), "aug_flip_of_1.jpg")
save(ImageEnhance.Brightness(bases[2]).enhance(1.1), "aug_bright_of_2.jpg")
save(bases[3].transpose(Image.Transpose.FLIP_LEFT_RIGHT).transpose(Image.Transpose.ROTATE_270), "aug_flip270_of_3.jpg")

H = np.stack([su.phash_8_orientations(p) for p in paths])
pairs = su.near_duplicate_pairs(H, 5)
found = {(names[a], names[b]) for a, b, d in pairs}
print("pairs found:", found)
expected = [("orig_0.jpg","aug_rot90_of_0.jpg"),("orig_1.jpg","aug_flip_of_1.jpg"),
            ("orig_2.jpg","aug_bright_of_2.jpg"),("orig_3.jpg","aug_flip270_of_3.jpg")]
for e in expected:
    assert e in found or e[::-1] in found, f"MISSED {e}"
# no false positives between unrelated originals
for a, b, d in pairs:
    na, nb = names[a], names[b]
    assert ("aug" in na or "aug" in nb), f"false positive {na} {nb} d={d}"
print("near-duplicate test OK (4/4 detected, 0 false positives)")

# brute-force cross-check of the multi-index search (exactness)
brute = set()
n = len(paths)
for i in range(n):
    for j in range(i+1, n):
        d = min(int(su.popcount64(np.array([H[i,0] ^ H[j,o]]))[0]) for o in range(8))
        d2 = min(int(su.popcount64(np.array([H[j,0] ^ H[i,o]]))[0]) for o in range(8))
        if min(d, d2) <= 5: brute.add((i, j))
mih = {(a, b) for a, b, _ in pairs}
assert brute == mih, (brute ^ mih)
print("multi-index search == brute force:", len(mih), "pairs")

# timestamp parsing / grouping
assert su.parse_phone_timestamp("20231006_164208.jpg").second == 8
assert su.parse_phone_timestamp("20231006_165551(0).jpg").minute == 55
assert su.parse_phone_timestamp("IMG_20231006_164208.jpg") is not None
assert su.parse_phone_timestamp("PXL_20231006_164208123.jpg") is not None
assert su.parse_phone_timestamp("12345678_123456.jpg") is None     # month 56 invalid
assert su.parse_phone_timestamp("99999999_999999.jpg") is None
assert su.parse_phone_timestamp("test_Tomato leaf_1.jpg") is None
items = [("20231006_165550.jpg","Rice_Brown_Spot"), ("20231006_165551(0).jpg","Rice_Brown_Spot"),
         ("20231006_165600.jpg","Rice_Brown_Spot"),   # chained: 9s after previous
         ("20231006_170500.jpg","Rice_Brown_Spot"),   # 9 min later -> new group (singleton)
         ("20231006_165551.jpg","Rice_Leaf_Blast"),   # other class -> not grouped with Brown Spot
         ("aug_0_101.jpg","Rice_Leaf_Blast")]
g = su.timestamp_groups(items, 60)
print("timestamp groups:", g)
assert g == [[0, 1, 2]]
print("timestamp grouping OK (chained, class-aware, invalid dates rejected)")

# split: groups are never split, ratio close to 30%, deterministic, both sides present
groups = {}
r = random.Random(1)
for k in range(200):
    groups[f"g{k}"] = {"size": r.choice([1,1,1,2,3,8]), "stratum": r.choice(["other|square|<300","phone|landscape|>800"])}
a1 = su.split_groups(groups, 0.30, 42, "Rice_Brown_Spot")
a2 = su.split_groups(groups, 0.30, 42, "Rice_Brown_Spot")
assert a1 == a2
tot = sum(g["size"] for g in groups.values())
val = sum(groups[g]["size"] for g, s in a1.items() if s == "b")
print(f"holdout fraction = {val/tot:.3f}")
assert abs(val/tot - 0.30) < 0.03
for st in {"other|square|<300","phone|landscape|>800"}:
    sides = {a1[g] for g, v in groups.items() if v["stratum"] == st}
    assert sides == {"a","b"}
# tiny class: 2 groups -> one each side; 1 group -> 'a'
assert sorted(su.split_groups({"x":{"size":1,"stratum":"s"},"y":{"size":1,"stratum":"s"}}, 0.3, 42, "t").values()) == ["a","b"]
assert list(su.split_groups({"x":{"size":5,"stratum":"s"}}, 0.3, 42, "t").values()) == ["a"]
print("group split OK (no group split, ~30%, deterministic, both sides per stratum)")
