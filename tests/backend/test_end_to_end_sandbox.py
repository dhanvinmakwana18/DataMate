"""
End-to-end test: load CSV from input folder, compute mean with pandas,
write result to output folder. Verifies the sandbox works end-to-end.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

import pandas as pd
from datamate.core.agent.tools.sandbox_runner import run_in_sandbox  # noqa: E402


def test_end_to_end_sandbox_csv_processing(tmp_path: Path):
    # Create input CSV
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    df = pd.DataFrame({"value": [10, 20, 30, 40, 50]})
    df.to_csv(input_dir / "input_data.csv", index=False)

    code = """
import pandas as pd
import os

# Read CSV from input folder (DATAMATE_INPUT_DIR points to it)
input_dir = os.environ.get("DATAMATE_INPUT_DIR", ".")
input_path = os.path.join(input_dir, "input_data.csv")
df = pd.read_csv(input_path)
print(f'Loaded {len(df)} rows')

# Compute mean of a numeric column
mean_val = df['value'].mean()
print(f'Mean of value column: {mean_val:.2f}')

# Write result to output folder (cwd)
with open('result.txt', 'w') as f:
    f.write(f'mean_value={mean_val:.2f}\\n')
print('Result written to output folder')
"""

    result = run_in_sandbox(code, input_files={"input_data.csv": df.to_csv(index=False)})

    print("STATUS:", result["status"])
    print("RETURNCODE:", result["returncode"])
    print("STDOUT:", result["stdout"])
    print("STDERR:", result["stderr"])
    print("OUTPUT FILES:", result["output_files"])

    assert result["status"] == "success", result["stderr"]
    assert "Loaded 5 rows" in result["stdout"], result["stdout"]
    assert "Mean of value column: 30.00" in result["stdout"], result["stdout"]
    assert "Result written to output folder" in result["stdout"], result["stdout"]
    assert "result.txt" in result["output_files"], result["output_files"]
    assert "mean_value=30.00" in result["output_files"]["result.txt"], result["output_files"]["result.txt"]
