"""
Room 2 (Data Processing) - Room Orchestrator
Coordinates Agents 6 to 10:
- Agent 6: DataQualityAgent (quality assessment & IQR outliers)
- Agent 7: DataCleanerAgent (deterministic deduplication & imputation)
- Agent 8: FeatureEngineerAgent (leakage-free feature generation, optional when target_col given)
- Agent 9: DataValidatorAgent (schema contract gate before Room 3)
- Agent 10: ChunkingAgent (batch partitioning for large datasets > chunking_threshold)
"""

from typing import Any, Dict, List, Optional
import pandas as pd

from backend.agents.room2_processing.data_quality_agent import DataQualityAgent
from backend.agents.room2_processing.data_cleaner_agent import DataCleanerAgent
from backend.agents.room2_processing.feature_engineer_agent import FeatureEngineerAgent
from backend.agents.room2_processing.data_validator_agent import DataValidatorAgent
from backend.agents.room2_processing.chunking_agent import ChunkingAgent

CHUNKING_ROW_THRESHOLD: int = 500_000


class DataProcessingRoom:
    """
    Room 2: Data Processing Department Orchestrator.
    Executes the deterministic processing pipeline:
    Quality Check (6) -> Chunking if large (10) -> Cleaning (7) -> Schema Contract Validation (9) -> Optional Feature Engineering (8).
    """

    def __init__(self, chunking_threshold: int = CHUNKING_ROW_THRESHOLD):
        self.chunking_threshold = chunking_threshold
        self.quality_agent = DataQualityAgent()
        self.cleaner_agent = DataCleanerAgent()
        self.feature_engineer = FeatureEngineerAgent()
        self.validator_agent = DataValidatorAgent()
        self.chunking_agent = ChunkingAgent()

    def execute(
        self,
        df: pd.DataFrame,
        cleaning_rules: Optional[Dict[str, Any]] = None,
        schema_contract: Optional[Dict[str, Any]] = None,
        target_col: Optional[str] = None,
        run_feature_engineering: bool = False,
        batch_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Execute the Room 2 processing workflow.
        Blocks downstream execution if the schema contract (Agent 9) fails.
        """
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("DataProcessingRoom requires a non-empty pandas DataFrame.")

        agents_executed: List[str] = []

        # Step 1: Data Quality Inspection (Agent 6)
        quality_res = self.quality_agent.execute(df=df)
        agents_executed.append(self.quality_agent.name)

        # Step 2: Optional Chunked Processing for Large DataFrames (Agent 10 + Agent 7)
        chunked_mode = len(df) > self.chunking_threshold or batch_size is not None
        if chunked_mode:
            chunk_res = self.chunking_agent.execute(df=df, batch_size=batch_size)
            agents_executed.append(self.chunking_agent.name)
            chunks = chunk_res["output"]["chunks"]

            cleaned_chunks: List[pd.DataFrame] = []
            combined_change_log: List[Dict[str, Any]] = []
            for batch_df in chunks:
                c_res = self.cleaner_agent.execute(df=batch_df, rules=cleaning_rules)
                cleaned_chunks.append(c_res["output"])
                combined_change_log.extend(c_res["change_log"])

            agents_executed.append(self.cleaner_agent.name)
            cleaned_df = self.chunking_agent.merge_chunks(cleaned_chunks)
            # Final global deduplication across chunk boundaries if enabled
            if (cleaning_rules or {}).get("drop_duplicates", True):
                cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)
        else:
            clean_res = self.cleaner_agent.execute(df=df, rules=cleaning_rules)
            agents_executed.append(self.cleaner_agent.name)
            cleaned_df = clean_res["output"]
            combined_change_log = clean_res["change_log"]

        # Step 3: Schema Contract Gate (Agent 9)
        val_res = self.validator_agent.execute(df=cleaned_df, schema=schema_contract)
        agents_executed.append(self.validator_agent.name)

        if not val_res["valid"]:
            return {
                "status": "FAILED",
                "data": None,
                "quality_report": quality_res["output"],
                "change_log": combined_change_log,
                "validation": val_res["output"],
                "feature_engineering": None,
                "agents_executed": agents_executed,
                "error": f"Schema contract validation failed: {'; '.join(val_res['errors'])}",
            }

        # Step 4: Optional Feature Engineering (Agent 8)
        fe_output = None
        if run_feature_engineering and target_col:
            fe_res = self.feature_engineer.execute(df=cleaned_df, target_col=target_col)
            agents_executed.append(self.feature_engineer.name)
            fe_output = fe_res["output"]

        return {
            "status": "SUCCESS",
            "data": cleaned_df,
            "rows_before": len(df),
            "rows_after": len(cleaned_df),
            "quality_report": quality_res["output"],
            "change_log": combined_change_log,
            "validation": val_res["output"],
            "feature_engineering": fe_output,
            "chunked_mode": chunked_mode,
            "agents_executed": agents_executed,
        }
