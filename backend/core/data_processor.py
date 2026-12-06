import pandas as pd

def auto_detect_schema(csv_path):
    df = pd.read_csv(csv_path)
    
    schema = {
        "columns": df.columns.tolist(),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.to_dict().items()},
        "rows": len(df),
        "nulls": df.isnull().sum().to_dict(),
        "categorical": df.select_dtypes('object').columns.tolist(),
        "numeric": df.select_dtypes('number').columns.tolist()
    }
    
    return schema
