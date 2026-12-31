"""
merge_kb.py - safely append the verified Rice / Potato / Tomato rows to Full_KB_Dataset.csv

Usage (run from the folder that contains Full_KB_Dataset.csv):
    python merge_kb.py Full_KB_Dataset.csv kb_rice_verified.csv kb_potato_tomato_verified.csv

What it does:
  1. Checks every file has the same 6 columns.
  2. Checks every new (Crop, Disease) already exists in the KB (case-insensitive). If a name does
     not match, it prints the KB's real names and STOPS without changing anything.
  3. Checks no new (Crop, Disease, Features) row already exists in the KB or twice in the new files.
  4. Makes a timestamped backup, then writes the merged file (same encoding as the original).
Nothing is overwritten if any check fails.
"""
import sys, shutil, time, io
import pandas as pd

COLS = ["Crop", "Disease", "Features", "Description", "Source", "Dosage_Verified"]

def read(path):
    raw = open(path, "rb").read()
    enc = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    df = pd.read_csv(io.StringIO(raw.decode(enc)), dtype=str, keep_default_na=False)
    return df, enc

def main(kb_path, new_paths):
    kb, enc = read(kb_path)
    if list(kb.columns) != COLS:
        sys.exit(f"STOP: KB columns are {list(kb.columns)}, expected {COLS}")
    news = []
    for p in new_paths:
        d, _ = read(p)
        if list(d.columns) != COLS:
            sys.exit(f"STOP: {p} columns are {list(d.columns)}, expected {COLS}")
        news.append(d)
    new = pd.concat(news, ignore_index=True)
    for c in COLS:
        if (new[c].str.strip() == "").any():
            sys.exit(f"STOP: empty value in column {c} of the new rows")

    low = lambda s: s.str.strip().str.lower()
    kb_pairs = set(zip(low(kb.Crop), low(kb.Disease)))
    bad = sorted({(c, d) for c, d in zip(new.Crop, new.Disease) if (c.strip().lower(), d.strip().lower()) not in kb_pairs})
    if bad:
        print("STOP: these (Crop, Disease) names are not in the KB. KB names for those crops:")
        for c in sorted({b[0] for b in bad}):
            print(" ", c, "->", sorted(kb[kb.Crop.str.lower() == c.lower()].Disease.unique()))
        print("Not matching:", bad)
        sys.exit(1)

    key = lambda d: list(zip(low(d.Crop), low(d.Disease), low(d.Features)))
    existing = set(key(kb))
    clash = [k for k in key(new) if k in existing]
    dup_new = [k for k in set(key(new)) if key(new).count(k) > 1]
    if clash or dup_new:
        print("STOP: duplicate (Crop, Disease, Features):", {"already_in_KB": clash, "twice_in_new": dup_new})
        sys.exit(1)

    backup = kb_path.replace(".csv", f"_backup_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    shutil.copy2(kb_path, backup)
    merged = pd.concat([kb, new], ignore_index=True)
    merged.to_csv(kb_path, index=False, encoding=enc)
    print(f"OK: {len(kb)} existing + {len(new)} new = {len(merged)} rows. Backup: {backup}")
    print(new.groupby(["Crop", "Disease"]).size().to_string())

if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
