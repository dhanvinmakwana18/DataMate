import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import time
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

class VisualizationSpecialist:
    def __init__(self):
        project_root = Path(__file__).resolve().parent.parent.parent
        self.output_dir = project_root / "datamate" / "reports" / "images"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Apply a professional styling
        try:
            plt.style.use("seaborn-v0_8-whitegrid")
        except:
            pass

    def recommend_viz_type(self, df: pd.DataFrame, target_col: str):
        # Stub logic
        return "Correlation Heatmap and Target Distribution"

    def create_charts(self, df: pd.DataFrame, target_col: str) -> dict:
        """Generates required charts and returns their file paths."""
        print("[Data Viz Specialist] Rendering professional visualizations...")
        paths = {}
        timestamp = int(time.time())
        
        # 1. Target Distribution
        plt.figure(figsize=(8, 5))
        if pd.api.types.is_numeric_dtype(df[target_col]) and df[target_col].nunique() > 20:
            sns.histplot(df[target_col], kde=True, color='#1E3A8A')
        else:
            sns.countplot(y=df[target_col], palette='Blues_r')
        plt.title(f"Distribution of {target_col}")
        plt.tight_layout()
        dist_path = self.output_dir / f"dist_{timestamp}.png"
        plt.savefig(dist_path, dpi=150)
        plt.close()
        paths['target_distribution'] = str(dist_path)
        
        # 2. Correlation Heatmap
        num_df = df.select_dtypes(include=[np.number])
        if not num_df.empty and num_df.shape[1] > 1:
            plt.figure(figsize=(10, 8))
            corr = num_df.corr()
            sns.heatmap(corr, annot=False, cmap='coolwarm', vmin=-1, vmax=1)
            plt.title("Feature Correlation Matrix")
            plt.tight_layout()
            heat_path = self.output_dir / f"heat_{timestamp}.png"
            plt.savefig(heat_path, dpi=150)
            plt.close()
            paths['correlation_heatmap'] = str(heat_path)

        # 3. PCA 2D projection for visual data mining. All transformations are
        # exploratory; model preprocessing remains inside train-only pipelines.
        numeric = df.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
        if numeric.shape[0] >= 2 and numeric.shape[1] >= 2:
            numeric = numeric.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
            if numeric.shape[1] >= 2:
                values = SimpleImputer(strategy='median').fit_transform(numeric)
                values = StandardScaler().fit_transform(values)
                projection = PCA(n_components=2, random_state=42).fit_transform(values)
                plt.figure(figsize=(8, 6))
                target = df[target_col] if target_col in df else None
                if target is not None and target.nunique(dropna=True) <= 10:
                    sns.scatterplot(x=projection[:, 0], y=projection[:, 1], hue=target.astype(str), alpha=0.75)
                else:
                    sns.scatterplot(x=projection[:, 0], y=projection[:, 1], alpha=0.75)
                plt.title('PCA 2D Projection')
                plt.xlabel('Principal Component 1')
                plt.ylabel('Principal Component 2')
                plt.tight_layout()
                pca_path = self.output_dir / f"pca_{timestamp}.png"
                plt.savefig(pca_path, dpi=150)
                plt.close()
                paths['pca_2d_projection'] = str(pca_path)

        return paths

    def generate_dashboard(self, df: pd.DataFrame, target_col: str):
        return self.create_charts(df, target_col)
