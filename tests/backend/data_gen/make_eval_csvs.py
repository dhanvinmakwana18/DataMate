"""Generate 10 messy CSV files for DataMate evaluation dataset."""
import numpy as np
import pandas as pd
from pathlib import Path


def generate_all(output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    created = {}

    # 1. Clean Titanic-like
    titanic = pd.DataFrame({
        "PassengerId": range(1, 21),
        "Survived": [0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1],
        "Pclass": [3, 1, 3, 1, 3, 1, 1, 3, 2, 1, 3, 1, 1, 3, 1, 3, 3, 1, 3, 1],
        "Sex": ["male", "female", "male", "male", "male", "female", "female",
                "male", "female", "male", "female", "female", "male", "female",
                "male", "male", "male", "female", "female", "female"],
        "Age": [22, 38, 26, 26, 39, 63, 58, 71, 18, 35, 24, 39, 39, 39, 27, 24,
                24, 22, 14, 4],
        "Fare": [7.25, 71.28, 7.92, 7.92, 0.0, 7.92, 50.49, 49.50, 12.0, 151.0,
                 0.0, 27.0, 27.0, 7.22, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0],
        "Embarked": ["S", "C", "S", "S", "S", "C", "S", "S", "C", "C", "S",
                     "C", "C", "S", "S", "S", "S", "C", "S", "C"],
    })
    path = output_dir / "titanic.csv"
    titanic.to_csv(path, index=False)
    created["titanic"] = path

    # 2. Iris classification
    iris = pd.DataFrame({
        "sepal_length": [5.1, 4.9, 4.7, 4.6, 5.0, 5.4, 4.6, 5.0, 4.4, 4.9,
                         5.4, 4.8, 5.8, 5.7, 5.4, 5.1, 5.7, 5.1, 5.4, 5.1],
        "sepal_width": [3.5, 3.0, 3.2, 3.1, 3.6, 3.9, 3.4, 3.4, 2.9, 3.1,
                        3.7, 3.4, 2.7, 3.8, 3.9, 3.6, 3.9, 3.4, 3.4, 2.9],
        "petal_length": [1.4, 1.4, 1.3, 1.5, 1.4, 1.7, 1.4, 1.5, 1.4, 1.5,
                         1.5, 1.3, 5.1, 5.5, 5.3, 5.1, 5.3, 5.5, 5.4, 5.1],
        "petal_width": [0.2, 0.2, 0.2, 0.2, 0.2, 0.4, 0.2, 0.2, 0.2, 0.4,
                        0.4, 0.2, 1.9, 1.7, 2.0, 1.5, 1.7, 1.3, 1.7, 1.5],
        "species": ["setosa"] * 10 + ["virginica"] * 10,
    })
    path = output_dir / "iris.csv"
    iris.to_csv(path, index=False)
    created["iris"] = path

    # 3. Boston housing-like regression (20 rows for ML trainer)
    boston = pd.DataFrame({
        "crim": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
                 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0],
        "zn": [0.0] * 20,
        "indus": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0,
                  12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0],
        "nox": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3,
                1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3],
        "rm": [6.0, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9,
               7.0, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9],
        "age": [60, 61, 62, 63, 64, 65, 66, 67, 68, 69,
                70, 71, 72, 73, 74, 75, 76, 77, 78, 79],
        "dis": [4.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9,
                5.0, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9],
        "medv": [24.0, 21.6, 34.7, 33.4, 36.2, 28.7, 22.9, 27.1, 16.5, 18.9,
                 25.0, 22.0, 30.0, 35.0, 28.0, 26.0, 24.0, 23.0, 29.0, 31.0],
    })
    path = output_dir / "boston.csv"
    boston.to_csv(path, index=False)
    created["boston"] = path

    # 4. Wine quality regression (20 rows)
    wine = pd.DataFrame({
        "fixed_acidity": [7.4, 7.8, 7.8, 11.2, 7.4, 7.9, 7.3, 8.0, 7.6, 7.2,
                          7.5, 7.7, 7.8, 7.6, 7.9, 7.3, 8.0, 7.6, 7.2, 7.5],
        "volatile_acidity": [0.70, 0.88, 0.76, 0.28, 0.70, 0.65, 0.82, 0.71,
                             0.68, 0.73, 0.69, 0.77, 0.80, 0.74, 0.85, 0.72,
                             0.78, 0.66, 0.81, 0.69],
        "citric_acid": [0.0, 0.0, 0.04, 0.56, 0.0, 0.02, 0.03, 0.05, 0.0, 0.04,
                        0.06, 0.02, 0.03, 0.01, 0.05, 0.04, 0.02, 0.03, 0.04, 0.0],
        "residual_sugar": [1.9, 2.6, 2.3, 1.9, 1.9, 2.1, 2.4, 2.0, 2.2, 1.8,
                           2.0, 2.5, 2.2, 2.3, 2.1, 2.6, 2.4, 2.3, 2.0, 1.9],
        "chlorides": [0.076, 0.098, 0.092, 0.075, 0.076, 0.080, 0.090, 0.072,
                      0.084, 0.078, 0.079, 0.082, 0.088, 0.079, 0.085, 0.073,
                      0.081, 0.075, 0.083, 0.077],
        "free_sulfur_dioxide": [11.0, 25.0, 15.0, 17.0, 11.0, 13.0, 22.0, 18.0,
                               20.0, 14.0, 16.0, 23.0, 26.0, 16.0, 24.0, 15.0,
                               17.0, 14.0, 21.0, 16.0],
        "total_sulfur_dioxide": [34.0, 67.0, 54.0, 60.0, 34.0, 40.0, 55.0, 48.0,
                                 50.0, 44.0, 46.0, 58.0, 65.0, 49.0, 58.0, 47.0,
                                 49.0, 45.0, 52.0, 48.0],
        "density": [0.9978, 0.9968, 0.9970, 0.9980, 0.9978, 0.9976, 0.9969, 0.9971,
                    0.9972, 0.9979, 0.9977, 0.9967, 0.9968, 0.9979, 0.9966,
                    0.9977, 0.9969, 0.9978, 0.9968, 0.9970],
        "pH": [3.51, 3.20, 3.26, 3.16, 3.51, 3.48, 3.22, 3.24, 3.28, 3.18,
               3.44, 3.19, 3.21, 3.27, 3.14, 3.50, 3.23, 3.25, 3.17, 3.52],
        "sulphates": [0.56, 0.68, 0.65, 0.58, 0.56, 0.58, 0.66, 0.62, 0.64,
                      0.60, 0.62, 0.66, 0.69, 0.66, 0.70, 0.64, 0.67, 0.61,
                      0.69, 0.63],
        "alcohol": [9.4, 9.8, 9.8, 9.8, 9.4, 9.6, 9.7, 9.5, 9.6, 9.3,
                    9.5, 9.7, 9.9, 9.6, 9.9, 9.3, 9.6, 9.4, 9.8, 9.5],
        "quality": [0, 1, 0, 1, 0, 0, 1, 0, 1, 0,
                    1, 1, 1, 0, 1, 0, 1, 0, 1, 0],
    })
    path = output_dir / "wine.csv"
    wine.to_csv(path, index=False)
    created["wine"] = path

    # 5. Diabetes regression
    diabetes = pd.DataFrame({
        "age": [50, 55, 60, 45, 40],
        "sex": [1, 0, 1, 0, 1],
        "bmi": [25.0, 30.0, 28.0, 22.0, 24.0],
        "bp": [80, 90, 85, 70, 75],
        "s1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "s2": [2.0, 3.0, 4.0, 5.0, 6.0],
        "s3": [3.0, 4.0, 5.0, 6.0, 7.0],
        "s4": [4.0, 5.0, 6.0, 7.0, 8.0],
        "s5": [5.0, 6.0, 7.0, 8.0, 9.0],
        "s6": [6.0, 7.0, 8.0, 9.0, 10.0],
        "target": [150, 160, 170, 140, 155],
    })
    path = output_dir / "diabetes.csv"
    diabetes.to_csv(path, index=False)
    created["diabetes"] = path

    # 6. Breast cancer classification
    cancer = pd.DataFrame({
        "mean_radius": [10.0, 12.0, 11.0, 9.0, 13.0],
        "mean_texture": [15.0, 18.0, 17.0, 14.0, 19.0],
        "mean_perimeter": [80.0, 90.0, 85.0, 75.0, 95.0],
        "mean_area": [500.0, 600.0, 550.0, 450.0, 650.0],
        "mean_smoothness": [0.1, 0.12, 0.11, 0.09, 0.13],
        "diagnosis": ["M", "M", "M", "B", "M"],
    })
    path = output_dir / "breast_cancer.csv"
    cancer.to_csv(path, index=False)
    created["breast_cancer"] = path

    # 7. Digits classification (simplified)
    digits = pd.DataFrame({
        "pixel_0": [0, 0, 0, 0, 0],
        "pixel_1": [0, 0, 0, 0, 0],
        "pixel_2": [0, 0, 5, 0, 0],
        "pixel_3": [0, 0, 10, 0, 0],
        "pixel_4": [0, 0, 0, 0, 0],
        "label": [0, 1, 2, 0, 1],
    })
    path = output_dir / "digits.csv"
    digits.to_csv(path, index=False)
    created["digits"] = path

    # 8. California housing regression
    california = pd.DataFrame({
        "median_income": [3.0, 4.0, 5.0, 2.0, 6.0],
        "housing_median_age": [20, 30, 40, 10, 50],
        "total_rooms": [1000, 2000, 1500, 500, 2500],
        "total_bedrooms": [200, 400, 300, 100, 500],
        "population": [800, 1600, 1200, 400, 2000],
        "households": [300, 600, 450, 150, 750],
        "median_house_value": [200000, 300000, 250000, 150000, 350000],
    })
    path = output_dir / "california.csv"
    california.to_csv(path, index=False)
    created["california"] = path

    # 8. Adult income classification
    adult = pd.DataFrame({
        "age": [25, 38, 28, 45, 35],
        "workclass": ["Private", "Self-emp", "Private", "Private", "Private"],
        "fnlwgt": [100000, 200000, 150000, 300000, 120000],
        "education": ["Bachelors", "Masters", "Bachelors", "HS-grad", "Masters"],
        "occupation": ["Sales", "Exec-managerial", "Sales", "Transport-moving", "Exec-managerial"],
        "hours_per_week": [40, 50, 40, 40, 50],
        "income": ["<=50K", ">50K", "<=50K", "<=50K", ">50K"],
    })
    path = output_dir / "adult.csv"
    adult.to_csv(path, index=False)
    created["adult"] = path

    # 9. Credit card fraud classification (imbalanced)
    fraud = pd.DataFrame({
        "V1": [0.0, 1.0, -1.0, 0.5, -0.5],
        "V2": [1.0, -1.0, 0.0, -0.5, 0.5],
        "V3": [0.0, 0.0, 1.0, -1.0, 0.0],
        "V4": [1.0, -1.0, -1.0, 0.0, 0.0],
        "V5": [0.0, 0.0, 0.0, 1.0, -1.0],
        "V6": [1.0, 0.0, -1.0, 0.0, 0.0],
        "V7": [0.0, 1.0, 0.0, -1.0, -1.0],
        "V8": [-1.0, 0.0, 1.0, 0.0, 0.0],
        "amount": [100, 200, 50, 300, 75],
        "Class": [0, 0, 1, 0, 0],
    })
    path = output_dir / "credit_card_fraud.csv"
    fraud.to_csv(path, index=False)
    created["credit_card_fraud"] = path

    return created


if __name__ == "__main__":
    import tempfile
    d = generate_all(Path(tempfile.mkdtemp()))
    print(f"Generated {len(d)} files into {d}")
