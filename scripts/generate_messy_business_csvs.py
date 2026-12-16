"""Generate deterministic synthetic business CSVs with known data-quality problems.

The default output is a new temporary directory. Every mutation is recorded when
it is planted, so ground_truth.json does not rely on guessing which cells are bad.
No real people's names, contact details, or government identifiers are used.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union


DEFAULT_SEED = 20261214
REQUIRED_PROBLEM_TYPES = frozenset(
    {
        "mixed_date_format",
        "rupee_amount_text_indian_grouping",
        "gstin_wrong_length",
        "city_case_variant",
        "city_spelling_variant",
        "trailing_whitespace",
        "duplicate_customer",
        "blank_row",
        "missing_value",
        "blank_column",
        "leading_whitespace",
        "city_spacing_variant",
        "negative_quantity",
        "future_date",
        "percentage_above_100",
        "iqr_outlier",
        "total_mismatch",
    }
)

# GSTIN-style strings only: state code 00 marks them as synthetic. They are not
# presented as valid or registered identifiers.
GSTIN_A = "00ABCDE1234F1Z5"
GSTIN_B = "00FGHIJ5678K1Z5"
GSTIN_C = "00KLMNO9012P1Z5"
GSTIN_D = "00QRSTU3456V1Z5"


class _Dataset:
    """Build one CSV and its mutation records together."""

    def __init__(self, filename: str, fieldnames: Tuple[str, ...]) -> None:
        self.filename = filename
        self.fieldnames = fieldnames
        self.rows: List[Optional[Dict[str, object]]] = []
        self.problems: List[Dict[str, object]] = []

    def add_row(self, **values: object) -> int:
        if set(values) != set(self.fieldnames):
            missing = set(self.fieldnames) - set(values)
            extra = set(values) - set(self.fieldnames)
            raise ValueError(
                f"{self.filename}: row fields mismatch; missing={missing}, extra={extra}"
            )
        self.rows.append(values)
        return len(self.rows)

    def add_blank_row(self) -> int:
        self.rows.append(None)
        row = len(self.rows)
        self.add_problem(row, None, "blank_row", observed="", expected="no blank row")
        return row

    def add_problem(
        self,
        row: int,
        column: Optional[str],
        problem_type: str,
        **details: object,
    ) -> None:
        if row < 1 or row > len(self.rows):
            raise ValueError(f"{self.filename}: invalid problem row {row}")
        if column is not None and column not in self.fieldnames:
            raise ValueError(f"{self.filename}: unknown problem column {column}")
        problem: Dict[str, object] = {
            "file": self.filename,
            "column": column,
            "row": row,
            "type": problem_type,
        }
        problem.update(details)
        self.problems.append(problem)

    def write(self, output_dir: Path) -> Path:
        path = output_dir / self.filename
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(self.fieldnames)
            for row in self.rows:
                if row is None:
                    writer.writerow([])
                else:
                    writer.writerow([row[column] for column in self.fieldnames])
        return path


def _sales(rng: random.Random) -> _Dataset:
    data = _Dataset(
        "sales.csv",
        ("sale_id", "customer_id", "order_date", "quantity", "unit_price_rupee", "total_rupee"),
    )
    clean_price = rng.randrange(4, 9) * 250
    data.add_row(
        sale_id="S0001", customer_id="C0001", order_date="25/12/2026",
        quantity=2, unit_price_rupee=clean_price, total_rupee=2 * clean_price,
    )
    row = data.add_row(
        sale_id="S0002", customer_id="C0002", order_date="12/26/2026",
        quantity=1, unit_price_rupee=1200, total_rupee=1200,
    )
    data.add_problem(
        row, "order_date", "mixed_date_format",
        observed="12/26/2026", expected="2026-12-26", format="MM/DD/YYYY",
    )
    data.add_row(
        sale_id="S0003", customer_id="C0003", order_date="27/12/2026",
        quantity=3, unit_price_rupee=750, total_rupee=2250,
    )
    row = data.add_row(
        sale_id="S0004", customer_id="C0004", order_date="28/12/2026",
        quantity=4, unit_price_rupee=600, total_rupee=2000,
    )
    data.add_problem(
        row, "total_rupee", "total_mismatch", observed=2000, expected=2400,
    )
    row = data.add_row(
        sale_id="S0005", customer_id="C0005", order_date="29/12/2026",
        quantity=2, unit_price_rupee=50000, total_rupee="1,00,000",
    )
    data.add_problem(
        row, "total_rupee", "rupee_amount_text_indian_grouping",
        observed="1,00,000", expected=100000,
    )
    data.add_row(
        sale_id="S0006", customer_id="C0006", order_date="30/12/2026",
        quantity=1, unit_price_rupee=999, total_rupee=999,
    )
    row = data.add_row(
        sale_id="S0007", customer_id="C0007", order_date="15/01/2999",
        quantity=1, unit_price_rupee=100, total_rupee=100,
    )
    data.add_problem(
        row, "order_date", "future_date", observed="15/01/2999", expected="date <= reference date",
    )
    return data


def _customers() -> _Dataset:
    data = _Dataset(
        "customers.csv",
        ("customer_id", "customer_name", "gstin", "city", "email", "phone"),
    )
    first = dict(
        customer_id="C0001", customer_name="Customer 001", gstin=GSTIN_A,
        city="Mumbai", email="customer001@example.invalid", phone="",
    )
    data.add_row(**first)
    data.add_problem(
        1, "phone", "blank_column", observed="", expected="at least one non-empty value",
    )
    row = data.add_row(
        customer_id="C0002", customer_name="Customer 002 ", gstin=GSTIN_B,
        city="mumbai", email="customer002@example.invalid", phone="",
    )
    data.add_problem(
        row, "customer_name", "trailing_whitespace",
        observed="Customer 002 ", expected="Customer 002",
    )
    data.add_problem(
        row, "city", "city_case_variant", observed="mumbai", expected="Mumbai",
    )
    row = data.add_row(
        customer_id="C0003", customer_name="Customer 003", gstin=GSTIN_A[:-1],
        city="Bombay", email="customer003@example.invalid", phone="",
    )
    data.add_problem(
        row, "gstin", "gstin_wrong_length", observed=GSTIN_A[:-1],
        expected="15 characters", actual_length=len(GSTIN_A[:-1]),
    )
    data.add_problem(
        row, "city", "city_spelling_variant", observed="Bombay", expected="Mumbai",
    )
    row = data.add_row(
        customer_id="C0004", customer_name="Customer 004", gstin=GSTIN_C,
        city="New Delhi", email="", phone="",
    )
    data.add_problem(
        row, "email", "missing_value", observed="", expected="non-empty email",
    )
    data.add_blank_row()
    row = data.add_row(**first)
    data.add_problem(
        row, "customer_id", "duplicate_customer",
        observed="C0001", expected="unique customer_id", duplicate_of_row=1,
    )
    row = data.add_row(
        customer_id="C0005", customer_name="Customer 005", gstin=GSTIN_D + "5",
        city="Bangalore", email="customer005@example.invalid", phone="",
    )
    data.add_problem(
        row, "gstin", "gstin_wrong_length", observed=GSTIN_D + "5",
        expected="15 characters", actual_length=len(GSTIN_D + "5"),
    )
    data.add_problem(
        row, "city", "city_spelling_variant", observed="Bangalore", expected="Bengaluru",
    )
    row = data.add_row(
        customer_id="C0006", customer_name=" Customer 006", gstin=GSTIN_B,
        city="New  Delhi", email="customer006@example.invalid", phone="",
    )
    data.add_problem(
        row, "customer_name", "leading_whitespace",
        observed=" Customer 006", expected="Customer 006",
    )
    data.add_problem(
        row, "city", "city_spacing_variant", observed="New  Delhi", expected="New Delhi",
    )
    row = data.add_row(
        customer_id="C0007", customer_name="Customer 007", gstin=GSTIN_C,
        city="Bengaluruu", email="customer007@example.invalid", phone="",
    )
    data.add_problem(
        row, "city", "city_spelling_variant", observed="Bengaluruu", expected="Bengaluru",
    )
    return data


def _inventory(rng: random.Random) -> _Dataset:
    data = _Dataset(
        "inventory.csv",
        (
            "sku", "product_name", "warehouse_city", "quantity_on_hand",
            "reorder_level", "stock_accuracy_percentage",
        ),
    )
    data.add_row(
        sku="SKU001", product_name="Widget A", warehouse_city="Mumbai",
        quantity_on_hand=rng.randrange(15, 31), reorder_level=5,
        stock_accuracy_percentage=98,
    )
    row = data.add_row(
        sku="SKU002", product_name="Widget B", warehouse_city="mumbai",
        quantity_on_hand=-3, reorder_level=5, stock_accuracy_percentage=97,
    )
    data.add_problem(
        row, "warehouse_city", "city_case_variant", observed="mumbai", expected="Mumbai",
    )
    data.add_problem(
        row, "quantity_on_hand", "negative_quantity", observed=-3, expected="quantity >= 0",
    )
    row = data.add_row(
        sku="SKU003", product_name="Widget C ", warehouse_city="Delhi",
        quantity_on_hand=10, reorder_level=2, stock_accuracy_percentage=99,
    )
    data.add_problem(
        row, "product_name", "trailing_whitespace", observed="Widget C ", expected="Widget C",
    )
    data.add_blank_row()
    row = data.add_row(
        sku="SKU004", product_name="Widget D", warehouse_city="Bombay",
        quantity_on_hand=8, reorder_level=2, stock_accuracy_percentage=96,
    )
    data.add_problem(
        row, "warehouse_city", "city_spelling_variant", observed="Bombay", expected="Mumbai",
    )
    data.add_row(
        sku="SKU005", product_name="Widget E", warehouse_city="Bengaluru",
        quantity_on_hand=0, reorder_level=5, stock_accuracy_percentage=100,
    )
    row = data.add_row(
        sku="SKU006", product_name="Widget F", warehouse_city="Mumbai",
        quantity_on_hand=1000, reorder_level=5, stock_accuracy_percentage=125,
    )
    data.add_problem(
        row, "quantity_on_hand", "iqr_outlier", observed=1000, expected="within 1.5*IQR bounds",
    )
    data.add_problem(
        row, "stock_accuracy_percentage", "percentage_above_100",
        observed=125, expected="percentage <= 100",
    )
    return data


def _expenses(rng: random.Random) -> _Dataset:
    data = _Dataset(
        "expenses.csv", ("expense_id", "department", "expense_date", "amount_rupee", "vendor_id")
    )
    data.add_row(
        expense_id="E0001", department="Sales", expense_date="25/12/2026",
        amount_rupee=rng.randrange(10, 31) * 1000, vendor_id="V0001",
    )
    row = data.add_row(
        expense_id="E0002", department="Operations", expense_date="12/26/2026",
        amount_rupee="1,00,000", vendor_id="V0002",
    )
    data.add_problem(
        row, "expense_date", "mixed_date_format",
        observed="12/26/2026", expected="2026-12-26", format="MM/DD/YYYY",
    )
    data.add_problem(
        row, "amount_rupee", "rupee_amount_text_indian_grouping",
        observed="1,00,000", expected=100000,
    )
    data.add_row(
        expense_id="E0003", department="Marketing", expense_date="27/12/2026",
        amount_rupee=45000, vendor_id="V0003",
    )
    row = data.add_row(
        expense_id="E0004", department="Operations", expense_date="28/12/2026",
        amount_rupee="2,50,500", vendor_id="V0004",
    )
    data.add_problem(
        row, "amount_rupee", "rupee_amount_text_indian_grouping",
        observed="2,50,500", expected=250500,
    )
    row = data.add_row(
        expense_id="E0005", department="Finance ", expense_date="29/12/2026",
        amount_rupee=15500, vendor_id="V0005",
    )
    data.add_problem(
        row, "department", "trailing_whitespace", observed="Finance ", expected="Finance",
    )
    data.add_blank_row()
    row = data.add_row(
        expense_id="E0006", department="Sales", expense_date="12/30/2026",
        amount_rupee=32000, vendor_id="V0006",
    )
    data.add_problem(
        row, "expense_date", "mixed_date_format",
        observed="12/30/2026", expected="2026-12-30", format="MM/DD/YYYY",
    )
    return data


def _suppliers(rng: random.Random) -> _Dataset:
    data = _Dataset(
        "suppliers.csv", ("supplier_id", "supplier_name", "gstin", "city", "contact_email")
    )
    data.add_row(
        supplier_id="SUP001", supplier_name="Supplier 001", gstin=GSTIN_A,
        city=rng.choice(["Mumbai", "Delhi", "Bengaluru"]),
        contact_email="sup001@example.invalid",
    )
    row = data.add_row(
        supplier_id="SUP002", supplier_name="Supplier 002", gstin=GSTIN_B[:-1],
        city="Bangalore", contact_email="sup002@example.invalid",
    )
    data.add_problem(
        row, "gstin", "gstin_wrong_length", observed=GSTIN_B[:-1],
        expected="15 characters", actual_length=len(GSTIN_B[:-1]),
    )
    data.add_problem(
        row, "city", "city_spelling_variant", observed="Bangalore", expected="Bengaluru",
    )
    row = data.add_row(
        supplier_id="SUP003", supplier_name="Supplier 003 ", gstin=GSTIN_C,
        city="delhi", contact_email="sup003@example.invalid",
    )
    data.add_problem(
        row, "supplier_name", "trailing_whitespace",
        observed="Supplier 003 ", expected="Supplier 003",
    )
    data.add_problem(
        row, "city", "city_case_variant", observed="delhi", expected="Delhi",
    )
    data.add_row(
        supplier_id="SUP004", supplier_name="Supplier 004", gstin=GSTIN_D,
        city="Delhi", contact_email="sup004@example.invalid",
    )
    data.add_blank_row()
    row = data.add_row(
        supplier_id="SUP005", supplier_name="Supplier 005", gstin=GSTIN_A,
        city="Bombay", contact_email="sup005@example.invalid",
    )
    data.add_problem(
        row, "city", "city_spelling_variant", observed="Bombay", expected="Mumbai",
    )
    return data


def _purchase_orders(rng: random.Random) -> _Dataset:
    data = _Dataset(
        "purchase_orders.csv",
        ("po_id", "supplier_id", "order_date", "quantity", "unit_price_rupee", "total_rupee"),
    )
    clean_price = rng.randrange(2, 7) * 100
    data.add_row(
        po_id="PO0001", supplier_id="SUP001", order_date="25/12/2026",
        quantity=5, unit_price_rupee=clean_price, total_rupee=5 * clean_price,
    )
    row = data.add_row(
        po_id="PO0002", supplier_id="SUP002", order_date="26/12/2026",
        quantity=-2, unit_price_rupee=100, total_rupee=-200,
    )
    data.add_problem(
        row, "quantity", "negative_quantity", observed=-2, expected="quantity >= 0",
    )
    row = data.add_row(
        po_id="PO0003", supplier_id="SUP003", order_date="27/12/2026",
        quantity=3, unit_price_rupee=200, total_rupee=500,
    )
    data.add_problem(
        row, "total_rupee", "total_mismatch", observed=500, expected=600,
    )
    row = data.add_row(
        po_id="PO0004", supplier_id="SUP004", order_date="12/28/2026",
        quantity=4, unit_price_rupee=150, total_rupee=600,
    )
    data.add_problem(
        row, "order_date", "mixed_date_format",
        observed="12/28/2026", expected="2026-12-28", format="MM/DD/YYYY",
    )
    row = data.add_row(
        po_id="PO0005", supplier_id="SUP005", order_date="29/12/2026",
        quantity=2, unit_price_rupee=50000, total_rupee="1,00,000",
    )
    data.add_problem(
        row, "total_rupee", "rupee_amount_text_indian_grouping",
        observed="1,00,000", expected=100000,
    )
    data.add_blank_row()
    return data


def _shipments(rng: random.Random) -> _Dataset:
    data = _Dataset(
        "shipments.csv", ("shipment_id", "sale_id", "ship_date", "destination_city", "status")
    )
    data.add_row(
        shipment_id="SH0001", sale_id="S0001", ship_date="25/12/2026",
        destination_city="Mumbai", status=rng.choice(["Shipped", "Delivered"]),
    )
    row = data.add_row(
        shipment_id="SH0002", sale_id="S0002", ship_date="12/26/2026",
        destination_city="mumbai", status="Shipped",
    )
    data.add_problem(
        row, "ship_date", "mixed_date_format",
        observed="12/26/2026", expected="2026-12-26", format="MM/DD/YYYY",
    )
    data.add_problem(
        row, "destination_city", "city_case_variant", observed="mumbai", expected="Mumbai",
    )
    row = data.add_row(
        shipment_id="SH0003", sale_id="S0003", ship_date="27/12/2026",
        destination_city="Bombay", status="Delivered",
    )
    data.add_problem(
        row, "destination_city", "city_spelling_variant", observed="Bombay", expected="Mumbai",
    )
    row = data.add_row(
        shipment_id="SH0004", sale_id="S0004", ship_date="28/12/2026",
        destination_city="Delhi ", status="In transit",
    )
    data.add_problem(
        row, "destination_city", "trailing_whitespace", observed="Delhi ", expected="Delhi",
    )
    row = data.add_row(
        shipment_id="SH0005", sale_id="S0005", ship_date="12/29/2026",
        destination_city="Bengaluru", status="In transit",
    )
    data.add_problem(
        row, "ship_date", "mixed_date_format",
        observed="12/29/2026", expected="2026-12-29", format="MM/DD/YYYY",
    )
    data.add_blank_row()
    return data


def _payments(rng: random.Random) -> _Dataset:
    data = _Dataset(
        "payments.csv", ("payment_id", "sale_id", "payment_date", "amount_rupee", "payment_status")
    )
    data.add_row(
        payment_id="PAY0001", sale_id="S0001", payment_date="25/12/2026",
        amount_rupee=rng.randrange(5, 16) * 100, payment_status="Paid",
    )
    row = data.add_row(
        payment_id="PAY0002", sale_id="S0002", payment_date="26/12/2026",
        amount_rupee="1,00,000", payment_status="Paid",
    )
    data.add_problem(
        row, "amount_rupee", "rupee_amount_text_indian_grouping",
        observed="1,00,000", expected=100000,
    )
    data.add_row(
        payment_id="PAY0003", sale_id="S0003", payment_date="27/12/2026",
        amount_rupee=2250, payment_status="Pending",
    )
    row = data.add_row(
        payment_id="PAY0004", sale_id="S0004", payment_date="12/28/2026",
        amount_rupee=2000, payment_status="Paid",
    )
    data.add_problem(
        row, "payment_date", "mixed_date_format",
        observed="12/28/2026", expected="2026-12-28", format="MM/DD/YYYY",
    )
    row = data.add_row(
        payment_id="PAY0005", sale_id="S0005", payment_date="29/12/2026",
        amount_rupee="2,50,500", payment_status="Refunded",
    )
    data.add_problem(
        row, "amount_rupee", "rupee_amount_text_indian_grouping",
        observed="2,50,500", expected=250500,
    )
    data.add_blank_row()
    data.add_row(
        payment_id="PAY0006", sale_id="S0006", payment_date="30/12/2026",
        amount_rupee=999, payment_status="Paid",
    )
    return data


def _build_datasets(seed: int) -> List[_Dataset]:
    rng = random.Random(seed)
    return [
        _sales(rng),
        _customers(),
        _inventory(rng),
        _expenses(rng),
        _suppliers(rng),
        _purchase_orders(rng),
        _shipments(rng),
        _payments(rng),
    ]


def generate_all(
    output_dir: Union[Path, str], seed: int = DEFAULT_SEED
) -> Dict[str, Path]:
    """Write eight CSVs and ground_truth.json; return paths by descriptive key."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    datasets = _build_datasets(seed)
    problems = [problem for data in datasets for problem in data.problems]

    missing_types = REQUIRED_PROBLEM_TYPES - {problem["type"] for problem in problems}
    if missing_types:
        raise RuntimeError(f"Generator omitted required problem types: {sorted(missing_types)}")

    created: Dict[str, Path] = {}
    for data in datasets:
        created[data.filename.removesuffix(".csv")] = data.write(output)

    manifest = {
        "schema_version": 1,
        "seed": seed,
        "row_numbering": "1-based data rows; header excluded; blank rows counted",
        "whole_row_problem_column": None,
        "csv_files": [data.filename for data in datasets],
        "problem_count": len(problems),
        "problems": problems,
    }
    ground_truth = output / "ground_truth.json"
    ground_truth.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    created["ground_truth"] = ground_truth
    return created


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination folder (default: a new system temporary folder)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    output_dir = args.output_dir or Path(tempfile.mkdtemp(prefix="datamate_messy_business_"))
    created = generate_all(output_dir, seed=args.seed)
    manifest = json.loads(created["ground_truth"].read_text(encoding="utf-8"))

    print(f"Output directory: {output_dir}")
    print(f"Seed: {args.seed}")
    print(f"Planted problems: {manifest['problem_count']}")
    print("Files:")
    for path in created.values():
        print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
