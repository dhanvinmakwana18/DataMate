# Spreadsheet-check ground-truth evaluation

Eight synthetic CSVs compared with every planted problem in `ground_truth.json`.
Reference date for future-date checks: `2027-01-01`.

Row-level scoring is used except exact duplicates (duplicate groups) and blank columns (whole columns). Clean canonical variants and the original row of a duplicate are context, not false alarms.

| Problem type | Ground truth | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| exact_duplicate_row | 1 | 1 | 0 | 0 | 1.000 | 1.000 |
| near_duplicate_text | 12 | 12 | 0 | 0 | 1.000 | 1.000 |
| missing_value | 1 | 1 | 0 | 0 | 1.000 | 1.000 |
| blank_row | 7 | 7 | 0 | 0 | 1.000 | 1.000 |
| blank_column | 1 | 1 | 0 | 0 | 1.000 | 1.000 |
| leading_or_trailing_whitespace | 6 | 6 | 0 | 0 | 1.000 | 1.000 |
| inconsistent_casing | 4 | 4 | 0 | 0 | 1.000 | 1.000 |
| mixed_date_format | 7 | 7 | 0 | 0 | 1.000 | 1.000 |
| number_stored_as_text | 6 | 6 | 0 | 0 | 1.000 | 1.000 |
| wrong_length_id | 3 | 3 | 0 | 0 | 1.000 | 1.000 |
| negative_quantity | 2 | 2 | 0 | 0 | 1.000 | 1.000 |
| future_date | 1 | 1 | 0 | 0 | 1.000 | 1.000 |
| percentage_above_100 | 1 | 1 | 0 | 0 | 1.000 | 1.000 |
| iqr_outlier | 1 | 1 | 8 | 0 | 0.111 | 1.000 |
| arithmetic_mismatch | 2 | 2 | 0 | 0 | 1.000 | 1.000 |

## Misses (false negatives)

None.

## False alarms (false positives)

- `iqr_outlier`: `expenses.csv`, column `amount_rupee`, row `4` — Column 'amount_rupee' has IQR outliers in rows 4 (bounds -71875 to 181125).
- `iqr_outlier`: `inventory.csv`, column `stock_accuracy_percentage`, row `7` — Column 'stock_accuracy_percentage' has IQR outliers in rows 7 (bounds 93.5 to 103.5).
- `iqr_outlier`: `payments.csv`, column `amount_rupee`, row `5` — Column 'amount_rupee' has IQR outliers in rows 5 (bounds -110221 to 187032).
- `iqr_outlier`: `purchase_orders.csv`, column `quantity`, row `2` — Column 'quantity' has IQR outliers in rows 2 (bounds -1 to 7).
- `iqr_outlier`: `purchase_orders.csv`, column `total_rupee`, row `5` — Column 'total_rupee' has IQR outliers in rows 5 (bounds -250 to 1750).
- `iqr_outlier`: `purchase_orders.csv`, column `unit_price_rupee`, row `5` — Column 'unit_price_rupee' has IQR outliers in rows 5 (bounds 75 to 275).
- `iqr_outlier`: `sales.csv`, column `total_rupee`, row `5` — Column 'total_rupee' has IQR outliers in rows 5 (bounds -438.75 to 3663.25).
- `iqr_outlier`: `sales.csv`, column `unit_price_rupee`, row `5` — Column 'unit_price_rupee' has IQR outliers in rows 5 (bounds 37.5 to 1737.5).

## Meaning of the metrics

Precision is the fraction of reported facts supported by ground truth. Recall is the fraction of ground-truth facts detected. N/A means the denominator is zero, not a perfect score.
