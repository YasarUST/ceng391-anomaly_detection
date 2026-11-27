"""Generate the fixed split CSVs for MVTec AD.

Example (Colab):
    python scripts/make_splits.py --data_root /content/data/mvtec

Writes one CSV per category to data/splits/mvtec/<category>.csv.
"""

import argparse
from pathlib import Path

from industrial_ad.data.splits import (MVTEC_FOCUS_CATEGORIES, build_mvtec_split, check_split,
                                       save_split, summarize)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", required=True, help="folder that contains the categories")
    parser.add_argument("--categories", nargs="+", default=MVTEC_FOCUS_CATEGORIES,
                        help="category names, or 'all' for every folder in data_root")
    parser.add_argument("--out_dir", default="data/splits/mvtec")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--sup_ratio", type=float, default=0.5)
    parser.add_argument("--sup_good_ratio", type=float, default=0.3,
                        help="share of test/good moved to sup_train (0 = old protocol)")
    args = parser.parse_args()

    root = Path(args.data_root)
    categories = args.categories
    if categories == ["all"]:
        categories = sorted(p.name for p in root.iterdir() if (p / "train" / "good").is_dir())

    for category in categories:
        df = build_mvtec_split(root, category, args.seed, args.val_ratio, args.sup_ratio,
                               args.sup_good_ratio)
        check_split(df)
        out_csv = Path(args.out_dir) / f"{category}.csv"
        save_split(df, out_csv)
        print(f"\n== {category} -> {out_csv} ({len(df)} images)")
        print(summarize(df).to_string())


if __name__ == "__main__":
    main()
