import logging
import os
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CSVLoaderAgent:
    """Agent to load, validate, and parse CSV files into clean pandas DataFrames with column metadata."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the CSVLoaderAgent."""
        self.config = kwargs
        logger.info("CSVLoaderAgent initialized with config: %s", self.config)

    def execute(self, **kwargs: Any) -> Dict[str, Any]:
        """
        Load and validate a CSV file.

        Args:
            file_path (str): Path to the CSV file.
            delimiter (str, optional): Delimiter used in the CSV. Defaults to ','.

        Returns:
            Dict[str, Any]: Dictionary containing:
                - dataframe (pd.DataFrame): Loaded DataFrame.
                - metadata (dict): Column metadata (names, dtypes, missing counts, etc.).
                - status (dict): Status info with keys 'success' (bool) and 'message' (str).
        """
        file_path: Optional[str] = kwargs.get("file_path")
        delimiter: str = kwargs.get("delimiter", ",")

        # Defensive validation
        if not isinstance(file_path, str) or not file_path:
            return self._error_response("Invalid or missing 'file_path' (must be a non-empty string).")
        if not isinstance(delimiter, str) or len(delimiter) != 1:
            return self._error_response("Invalid 'delimiter' (must be a single character string).")
        if not os.path.isfile(file_path):
            return self._error_response(f"File not found: {file_path}")

        try:
            df = pd.read_csv(file_path, delimiter=delimiter)
            logger.info("Successfully loaded CSV: %s (shape=%s)", file_path, df.shape)
        except Exception as e:
            logger.exception("Failed to load CSV: %s", file_path)
            return self._error_response(f"Error reading CSV: {e}")

        metadata = self._generate_metadata(df)
        return {
            "dataframe": df,
            "metadata": metadata,
            "status": {"success": True, "message": "CSV loaded successfully."}
        }

    def _generate_metadata(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate column-level metadata for the DataFrame."""
        meta = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "missing_counts": df.isnull().sum().to_dict(),
            "missing_percent": (df.isnull().mean() * 100).round(2).to_dict(),
            "sample_values": {col: df[col].dropna().head(3).tolist() for col in df.columns},
        }
        # Numeric summary for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            meta["numeric_summary"] = df[numeric_cols].describe().to_dict()
        return meta

    def _error_response(self, message: str) -> Dict[str, Any]:
        """Return a standardized error response."""
        logger.error(message)
        return {
            "dataframe": pd.DataFrame(),
            "metadata": {},
            "status": {"success": False, "message": message}
        }


if __name__ == "__main__":
    # Demonstration with a temporary CSV file
    import tempfile

    sample_csv = """id,name,age,salary,department
1,Alice,30,70000,Engineering
2,Bob,25,50000,Marketing
3,Charlie,35,80000,Engineering
4,Diana,28,60000,Sales
5,Eve,32,75000,Engineering
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(sample_csv)
        temp_path = f.name

    try:
        agent = CSVLoaderAgent()
        result = agent.execute(file_path=temp_path, delimiter=",")

        print("Status:", result["status"])
        if result["status"]["success"]:
            print("\nDataFrame:")
            print(result["dataframe"])
            print("\nMetadata:")
            for k, v in result["metadata"].items():
                print(f"  {k}: {v}")
    finally:
        os.unlink(temp_path)
