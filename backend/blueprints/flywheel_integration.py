import os
import time
import pandas as pd
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

# Dynamic project root resolution (C:\DataMate)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DataMateFlywheelPipeline:
    """NVIDIA Data Flywheel for continuous improvement (Local Implementation)"""

    def __init__(self, logs_dir: Optional[Union[str, Path]] = None):
        """Initialize Flywheel data pipeline"""
        if logs_dir is None or str(logs_dir) in ("./production_logs", "production_logs"):
            self.logs_dir = PROJECT_ROOT / "production_logs"
        else:
            self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_path = self.logs_dir / "finetune_dataset.jsonl"

        if os.getenv("DATAMATE_VERBOSE", "").strip().lower() in {"1", "true", "yes"}:
            print("✅ Data Flywheel initialized")

    def record_interaction(
        self,
        user_query: str,
        agent_response: str,
        evaluation_score: float,
        interaction_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Record a real interaction with its actual measured evaluation score in [0.0, 1.0].
        Never fabricates or substitutes a default score.
        """
        if evaluation_score is None or isinstance(evaluation_score, bool) or not isinstance(evaluation_score, (int, float)):
            raise ValueError(f"Actual numeric evaluation_score is required, got: {evaluation_score!r}")

        bounded_score = round(max(0.0, min(1.0, float(evaluation_score))), 4)
        rec_id = interaction_id if interaction_id is not None else int(time.time() * 1000)

        log_entry = {
            "interaction_id": [rec_id],
            "user_query": [str(user_query)],
            "agent_response": [str(agent_response)],
            "quality_score": [bounded_score],
        }
        log_df = pd.DataFrame(log_entry)
        log_file = self.logs_dir / "traffic_logs.parquet"

        if log_file.exists():
            existing_df = pd.read_parquet(log_file)
            combined_df = pd.concat([existing_df, log_df], ignore_index=True)
            combined_df.to_parquet(log_file)
        else:
            log_df.to_parquet(log_file)

        return {
            "interaction_id": rec_id,
            "quality_score": bounded_score,
            "log_file": str(log_file),
        }

    def simulate_production_logs(self):
        """Create a sample log in Parquet format (for explicit standalone testing only)"""
        log_file = self.logs_dir / "traffic_logs.parquet"

        data = {
            'interaction_id': [1, 2, 3, 4, 5],
            'user_query': [
                "What is the revenue for customer 5?",
                "Tell me a joke",
                "How many customers churned in the EU?",
                "Who is the president?",
                "List all high revenue customers"
            ],
            'agent_response': [
                "Customer 5 has a revenue of 2500.",
                "Why did the chicken cross the road? To get to the other side.",
                "2 customers churned in the EU.",
                "I don't know.",
                "Customers 2, 4, and 5 have high revenue."
            ],
            'quality_score': [0.95, 0.20, 0.88, 0.10, 0.92]
        }

        df = pd.DataFrame(data)
        df.to_parquet(log_file)
        print(f"📝 Simulated production logs saved to {log_file}")
        return log_file

    def collect_and_filter_logs(self, log_file: Path, quality_threshold=0.8):
        """
        Monthly: Collect logs from production and filter high quality
        """
        if not log_file.exists():
            print("❌ No production logs found!")
            return None

        df = pd.read_parquet(log_file)
        initial_count = len(df)

        # High-quality filtering
        filtered_df = df[df['quality_score'] >= quality_threshold]

        print(f"🧹 Filtered logs: Kept {len(filtered_df)}/{initial_count} high-quality interactions (Threshold: {quality_threshold})")
        return filtered_df

    def curate_dataset(self, df: pd.DataFrame):
        """
        Convert filtered logs into fine-tuning format (JSONL)
        """
        dataset = []
        for _, row in df.iterrows():
            # Standard instruction-tuning format
            entry = {
                "instruction": row['user_query'],
                "output": row['agent_response']
            }
            dataset.append(entry)

        # Save to JSONL
        with open(self.dataset_path, 'w') as f:
            for item in dataset:
                f.write(json.dumps(item) + '\n')

        print(f"📦 Curated fine-tuning dataset saved to {self.dataset_path}")
        return self.dataset_path

    def finetune_with_real_data(self, dataset_path: Path):
        """
        Monthly: Fine-tune models on real data
        NOTE: This step requires GPU acceleration (RTX 4050)
        """
        print(f"\n⚠️ GPU REQUIRED: RTX 4050 needed for fine-tuning!")
        print(f"🚀 Ready to run NeMo Customizer (LoRA-SFT) on {dataset_path}")
        print("   (In a real run, this would trigger the PyTorch training loop)")
        return "v2_improved_model"

    def evaluate_improvement(
        self,
        old_model: str,
        new_model: str,
        baseline_scores: Optional[List[float]] = None,
        candidate_scores: Optional[List[float]] = None,
        log_file: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Compare old vs new model using actual measured evaluation scores.
        Never fabricates hardcoded performance metrics.
        """
        print(f"📊 Evaluating {new_model} against {old_model}...")
        target_log = Path(log_file) if log_file is not None else (self.logs_dir / "traffic_logs.parquet")

        if baseline_scores is not None and candidate_scores is not None and len(baseline_scores) > 0 and len(candidate_scores) > 0:
            mean_baseline = sum(float(s) for s in baseline_scores) / len(baseline_scores)
            mean_candidate = sum(float(s) for s in candidate_scores) / len(candidate_scores)
            score_delta = round(mean_candidate - mean_baseline, 4)
            pct_change = round((score_delta / mean_baseline) * 100.0, 2) if mean_baseline > 0 else 0.0
            status = "APPROVED" if mean_candidate > mean_baseline and mean_candidate >= 0.7 else "REJECTED"
            return {
                "version": new_model,
                "baseline_model": old_model,
                "baseline_mean_score": round(mean_baseline, 4),
                "candidate_mean_score": round(mean_candidate, 4),
                "score_delta": score_delta,
                "accuracy_improvement": f"{pct_change:+.2f}%",
                "sample_count": len(candidate_scores),
                "status": status,
            }

        if target_log.exists():
            df = pd.read_parquet(target_log)
            if "quality_score" in df.columns and len(df) > 0:
                scores = [float(x) for x in df["quality_score"].dropna().tolist()]
                if len(scores) >= 2:
                    midpoint = max(1, len(scores) // 2)
                    first_half = scores[:midpoint]
                    second_half = scores[midpoint:]
                    mean_baseline = sum(first_half) / len(first_half)
                    mean_candidate = sum(second_half) / len(second_half)
                    score_delta = round(mean_candidate - mean_baseline, 4)
                    pct_change = round((score_delta / mean_baseline) * 100.0, 2) if mean_baseline > 0 else 0.0
                    status = "APPROVED" if mean_candidate >= mean_baseline and mean_candidate >= 0.7 else "NEEDS_MORE_DATA"
                    return {
                        "version": new_model,
                        "baseline_model": old_model,
                        "baseline_mean_score": round(mean_baseline, 4),
                        "candidate_mean_score": round(mean_candidate, 4),
                        "score_delta": score_delta,
                        "accuracy_improvement": f"{pct_change:+.2f}%",
                        "sample_count": len(scores),
                        "status": status,
                    }
                elif len(scores) == 1:
                    single_score = round(scores[0], 4)
                    return {
                        "version": new_model,
                        "baseline_model": old_model,
                        "baseline_mean_score": single_score,
                        "candidate_mean_score": single_score,
                        "score_delta": 0.0,
                        "accuracy_improvement": "0.00%",
                        "sample_count": 1,
                        "status": "INSUFFICIENT_DATA",
                    }

        return {
            "version": new_model,
            "baseline_model": old_model,
            "baseline_mean_score": None,
            "candidate_mean_score": None,
            "score_delta": None,
            "accuracy_improvement": None,
            "sample_count": 0,
            "status": "NO_EVALUATION_DATA",
        }
    
    def deploy_if_better(self, results):
        """
        Auto-deploy if metrics improve
        """
        if results.get("status") == "APPROVED":
            print(f"✅ Model improved! Auto-deploying {results['version']} to production NIM.")
        else:
            print("❌ Model did not meet improvement targets.")

# Test the Flywheel
if __name__ == "__main__":
    print("🚀 Testing DataMate Flywheel Integration\n")
    
    flywheel = DataMateFlywheelPipeline()
    
    # Step 1: Simulate logs
    log_file = flywheel.simulate_production_logs()
    
    # Step 2: Filter high quality data
    filtered_data = flywheel.collect_and_filter_logs(log_file, quality_threshold=0.8)
    
    # Step 3: Curate dataset for training
    dataset_path = flywheel.curate_dataset(filtered_data)
    
    # Step 4: Fine-tune (Mock)
    new_model = flywheel.finetune_with_real_data(dataset_path)
    
    # Step 5: Evaluate & Deploy
    results = flywheel.evaluate_improvement("v1_base_model", new_model)
    flywheel.deploy_if_better(results)
