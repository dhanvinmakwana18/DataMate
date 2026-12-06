"""
Generate 10 messy CSV files into a target directory.

Files produced:
1. empty.csv          - 0 bytes
2. duplicates.csv     - duplicate rows
3. outliers.csv       - extreme outlier values in a numeric column
4. whitespace.csv     - leading/trailing whitespace in string cells
5. semicolon.csv      - semicolon delimiter instead of comma
6. shiftjis.csv       - Shift-JIS encoded Japanese text
7. missing_40pct.csv  - ~40% missing values across cells
8. single_row.csv     - exactly one data row
9. constant_col.csv   - one column with identical values
10. emoji_cols.csv    - emoji column names
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_all(output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    created: dict[str, Path] = {}

    # 1. Empty file (0 bytes)
    empty_path = output_dir / "empty.csv"
    empty_path.write_text("", encoding="utf-8")
    created["empty"] = empty_path

    # 2. Duplicate rows
    dup = pd.DataFrame(
        {"id": [1, 2, 3, 1, 2], "name": ["a", "b", "c", "a", "b"], "val": [10, 20, 30, 10, 20]}
    )
    dup_path = output_dir / "duplicates.csv"
    dup.to_csv(dup_path, index=False, encoding="utf-8")
    created["duplicates"] = dup_path

    # 3. Outliers in a numeric column
    out = pd.DataFrame({"id": [1, 2, 3, 4, 5], "value": [10.0, 12.0, 11.0, 1000.0, 11.5]})
    out_path = output_dir / "outliers.csv"
    out.to_csv(out_path, index=False, encoding="utf-8")
    created["outliers"] = out_path

    # 4. Whitespace in string cells
    ws = pd.DataFrame({"name": [" Alice ", " Bob ", " Charlie "], "city": [" NY ", " LA ", " CHI "]})
    ws_path = output_dir / "whitespace.csv"
    ws.to_csv(ws_path, index=False, encoding="utf-8")
    created["whitespace"] = ws_path

    # 5. Semicolon delimiter
    sc = pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"], "val": [10, 20, 30]})
    sc_path = output_dir / "semicolon.csv"
    sc.to_csv(sc_path, sep=";", encoding="utf-8", index=False)
    created["semicolon"] = sc_path

    # 6. Shift-JIS encoding
    sj = pd.DataFrame({"名前": ["田中", "佐藤", "鈴木"], "値": [10, 20, 30]})
    sj_path = output_dir / "shiftjis.csv"
    sj.to_csv(sj_path, encoding="shift_jis", index=False)
    created["shiftjis"] = sj_path

    # 7. ~40% missing values
    np.random.seed(42)
    miss = pd.DataFrame({"a": range(20), "b": range(20, 40), "c": range(40, 60)})
    mask = np.random.random((20, 3)) < 0.4
    miss = miss.mask(mask)
    miss_path = output_dir / "missing_40pct.csv"
    miss.to_csv(miss_path, index=False, encoding="utf-8")
    created["missing_40pct"] = miss_path

    # 8. Single row
    single = pd.DataFrame({"id": [1], "name": ["only"], "val": [99]})
    single_path = output_dir / "single_row.csv"
    single.to_csv(single_path, index=False, encoding="utf-8")
    created["single_row"] = single_path

    # 9. Constant column
    const = pd.DataFrame({"constant": ["same"] * 5, "var": [1, 2, 3, 4, 5]})
    const_path = output_dir / "constant_col.csv"
    const.to_csv(const_path, index=False, encoding="utf-8")
    created["constant_col"] = const_path

    # 10. Emoji column names
    emoji = pd.DataFrame({"😀": [1, 2, 3], "🚀": [4, 5, 6], "name": ["a", "b", "c"]})
    emoji_path = output_dir / "emoji_cols.csv"
    emoji.to_csv(emoji_path, index=False, encoding="utf-8")
    created["emoji_cols"] = emoji_path

    return created


if __name__ == "__main__":
    import tempfile

    d = generate_all(Path(tempfile.mkdtemp()))
    print(f"Generated {len(d)} files into {d}")
