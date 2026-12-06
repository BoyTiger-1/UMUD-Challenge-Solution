"""Reproduce the UMUD Challenge submission U41_S55_U36 (private LB 0.22681).

The submission is an output-level weighted blend of six public Kaggle notebooks
(see README.md for authors, versions, licences). No model is trained here.

    U19 = 0.55*H + 0.05*mean(E, N) + 0.40*S
    U36 = U19 blended with W per target: pa_deg 30% W, fl_mm 35% W, mt_mm 100% W
    U41 = 0.55*G + 0.45*U36

Usage: python blend.py [components_dir] [output_csv]
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

COLS = ["pa_deg", "fl_mm", "mt_mm"]

# SHA-256 of the exact component files used for the competition submission.
SHA256 = {
    "H_honghanhhh.csv": "0760d727409c92955a6a105b5191c3363085b9547a5d512e52562bdfd41dd433",
    "E_easonyanyan.csv": "d7652cdd0ea25b70c9d381a12f8644abb2ba528aa2905940d4b1d0df0c52910f",
    "N_nilanjansaha123.csv": "26fa5cf916636fd071b6ba11c9ced56163f3b4976210a1046c85d5bb049d39f0",
    "S_soukeaizenz.csv": "e04b15d22ec3ff94aedb60a31dc6c39a1a9c5c318cdcce212de86d01e49b9323",
    "W_watehell.csv": "36828530841d9687ddd57f0a58310396ca870b857dfb8ef3608795b225c4f599",
    "G_shivateja005.csv": "087162624c7c660bc91ff92eaed5e907ba8dae9455358196339446b43334911a",
}
SUBMITTED_SHA256 = "807553715bce23a14c44801f858b10a4da09a4035080176727f6bfcd19919309"
# Column sums of the submitted file (309 rows); platform-independent check (float rounding differs by ~1e-14).
SUBMITTED_SUMS = {"pa_deg": 5180.634146925, "fl_mm": 25857.940928942073, "mt_mm": 6615.27532}


def find(root: Path, name: str) -> Path:
    hits = sorted(root.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def main(root: Path, out: Path, verify: bool = True) -> None:
    D = {}
    for name, digest in SHA256.items():
        p = find(root, name)
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        status = "OK" if got == digest else "MISMATCH"
        print(f"{name:24s} {status} {got[:12]}")
        if got != digest and verify:
            raise SystemExit(f"{name}: hash mismatch, expected {digest}")
        D[name[0]] = pd.read_csv(p).set_index("image_id")

    # Step 1: U19 (row order of H; blend computed in H's order, as submitted).
    H = D["H"]
    E, N, S = (D[k].loc[H.index] for k in "ENS")
    U19 = H.copy()
    U19[COLS] = 0.55 * H[COLS] + 0.05 * (E[COLS] + N[COLS]) / 2 + 0.40 * S[COLS]
    # The original pipeline wrote U19 to CSV and read it back; round-trip to match bit-for-bit.
    U19 = pd.read_csv(pd.io.common.StringIO(U19.reset_index().to_csv(index=False))).set_index("image_id")

    # Step 2: U36 = U19 + watehell U-Net, per-target weight on W.
    W = D["W"].loc[U19.index]
    U36 = U19.copy()
    for c, w in zip(COLS, [0.30, 0.35, 1.00]):
        U36[c] = (1 - w) * U19[c] + w * W[c]
    U36 = pd.read_csv(pd.io.common.StringIO(U36.reset_index().to_csv(index=False))).set_index("image_id")

    # Step 3: U41 = 55% shivateja005 geometry-first + 45% U36 (row order of G).
    G = D["G"]
    B = U36.loc[G.index]
    U41 = G * 0.55 + B * 0.45
    U41.reset_index().to_csv(out, index=False)

    print(f"wrote {out} rows={len(U41)}")
    diffs = {c: abs(float(U41[c].sum()) - s) for c, s in SUBMITTED_SUMS.items()}
    ok = len(U41) == 309 and all(d < 1e-6 for d in diffs.values())
    print("column-sum differences vs submitted file:", {c: f"{d:.1e}" for c, d in diffs.items()})
    print("MATCHES SUBMITTED FILE (to floating-point rounding)" if ok else "DIFFERS from submitted file")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    verify = "--no-verify" not in sys.argv
    root = Path(args[0]) if len(args) > 0 else Path(__file__).parent / "components"
    out = Path(args[1]) if len(args) > 1 else Path("submission.csv")
    main(root, out, verify)
