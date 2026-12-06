import streamlit as st
import sys
from pathlib import Path
import os

# Ensure the backend can be imported
sys.path.append(str(Path(__file__).parent))
from backend.agents.datamate import DataMateAgent
from backend.core.data_ingestion import DataIngestionManager

st.set_page_config(page_title="DataMate", page_icon="🔬", layout="wide")

st.title("🔬 DataMate")
st.markdown("Upload CSV files OR paste a dataset link below. The agent will autonomously clean, analyze, and train ML models on your data.")

col1, col2 = st.columns(2)
with col1:
    uploaded_files = st.file_uploader("1. Upload CSV Datasets", type=["csv"], accept_multiple_files=True)
with col2:
    source_url = st.text_input("2. Or Paste a Link (GitHub raw URL, API, or Kaggle ID e.g., kaggle:titanic)")

goal = st.text_input("Optional Business Goal (e.g., 'Predict customer churn based on income')")
mode = st.radio("Analysis Mode", ["Aggregate (Combine files together)", "Compare (Benchmark files against each other)"])
fast_mode = st.checkbox("⚡ Fast Mode (Sample data to 10,000 rows for instant results)", value=True)

if st.button("Run Analysis", type="primary"):
    if not uploaded_files and not source_url:
        st.warning("Please upload at least one CSV file OR provide a dataset link.")
    else:
        with st.spinner("Agent is crunching the numbers... This may take a Time."):
            file_paths = []
            
            # 1. Process Local Uploads
            if uploaded_files:
                os.makedirs("artifacts/uploads", exist_ok=True)
                for f in uploaded_files:
                    path = f"artifacts/uploads/{f.name}"
                    
                    # If fast mode is enabled, load with pandas and sample, otherwise just save
                    if fast_mode:
                        import pandas as pd
                        df = pd.read_csv(f)
                        if len(df) > 10000:
                            df = df.sample(10000, random_state=42)
                        df.to_csv(path, index=False)
                    else:
                        with open(path, "wb") as out:
                            out.write(f.read())
                    file_paths.append(path)
                    
            # 2. Process Remote Links via DataIngestionManager
            if source_url:
                import re
                
                # Smart parse: if user pasted the kaggle python snippet instead of just the ID
                parsed_url = source_url.strip()
                kaggle_match = re.search(r'kagglehub\.dataset_download\([\'"]([^\'"]+)[\'"]\)', parsed_url)
                if kaggle_match:
                    parsed_url = f"kaggle:{kaggle_match.group(1)}"
                
                st.info(f"Downloading remote dataset from: {parsed_url}...")
                ingestion_manager = DataIngestionManager()
                try:
                    if parsed_url.startswith("http"):
                        if "github" in parsed_url:
                            file_paths.extend(ingestion_manager.fetch_github(parsed_url))
                        else:
                            file_paths.extend(ingestion_manager.fetch_api(parsed_url))
                    elif parsed_url.startswith("kaggle:"):
                        file_paths.extend(ingestion_manager.fetch_kaggle(parsed_url.split(":", 1)[1]))
                    else:
                        # Fallback for comma separated or custom sources
                        file_paths.extend(ingestion_manager.resolve_compare(parsed_url))
                except Exception as e:
                    st.error(f"Failed to download remote dataset: {str(e)}")
                    st.stop()
                
            # Run agent
            agent = DataMateAgent()
            analysis_mode = "compare" if "Compare" in mode else "aggregate"
            
            try:
                result = agent.analyze(file_paths, goal, mode=analysis_mode)
                
                if 'error' in result:
                    st.error(f"Analysis failed: {result['error']}")
                else:
                    st.success("Analysis Complete!")
                    
                    # Display metrics nicely
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Data Quality Score", result.get('eda_summary', {}).get('data_quality_score', 'N/A'))
                    with col2:
                        st.metric("Best Model", result.get('best_model', {}).get('name', 'N/A'))
                    with col3:
                        acc = result.get('best_model', {}).get('accuracy', 0)
                        st.metric("Model Predictability", f"{acc*100:.1f}%")
                        
                    st.json(result)
                    
                    # Provide PDF download
                    if 'report_pdf' in result and os.path.exists(result['report_pdf']):
                        with open(result['report_pdf'], "rb") as pdf:
                            st.download_button(
                                label="📄 Download Report PDF",
                                data=pdf,
                                file_name=Path(result['report_pdf']).name,
                                mime="application/pdf",
                                use_container_width=True
                            )
            except Exception as e:
                st.error(f"Critical error: {str(e)}")
