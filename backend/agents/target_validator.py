# backend/agents/target_validator.py
"""
Pre-flight target column validation and automatic inference system.
Detects high-cardinality targets, ID columns, free-text, and provides actionable feedback.
"""

import pandas as pd
import numpy as np
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class TargetType(str, Enum):
    """Classification of target column types."""
    BINARY = "binary"
    MULTICLASS_LOW = "multiclass_low"      # 3-20 classes
    MULTICLASS_MEDIUM = "multiclass_medium" # 21-100 classes
    MULTICLASS_HIGH = "multiclass_high"     # 101-1000 classes
    HIGH_CARDINALITY = "high_cardinality"   # >1000 classes
    REGRESSION = "regression"
    ID_COLUMN = "id_column"
    FREE_TEXT = "free_text"
    DATETIME = "datetime"
    UNKNOWN = "unknown"


class ValidationSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    BLOCKING = "blocking"


@dataclass
class ValidationIssue:
    """Represents a validation finding with severity and actionable suggestion."""
    severity: ValidationSeverity
    code: str
    message: str
    suggestion: str
    metadata: Dict = field(default_factory=dict)


@dataclass
class TargetValidationResult:
    """Complete result of target column validation."""
    column_name: str
    target_type: TargetType
    cardinality: int
    total_rows: int
    null_count: int
    null_percentage: float
    issues: List[ValidationIssue] = field(default_factory=list)
    recommended_approach: str = ""
    fallback_strategies: List = field(default_factory=list)
    memory_estimate_mb: float = 0.0

    @property
    def is_valid_for_standard_training(self) -> bool:
        """Check if target is suitable for standard classification/regression."""
        return self.target_type in [
            TargetType.BINARY,
            TargetType.MULTICLASS_LOW,
            TargetType.MULTICLASS_MEDIUM,
            TargetType.REGRESSION
        ]

    @property
    def requires_fallback(self) -> bool:
        """Check if fallback strategy is needed."""
        return self.target_type in [
            TargetType.HIGH_CARDINALITY,
            TargetType.ID_COLUMN,
            TargetType.FREE_TEXT,
            TargetType.MULTICLASS_HIGH
        ]


class TargetInferenceEngine:
    """
    Automatic target column inference with heuristics for ID/username/free-text detection.
    """

    # Patterns that suggest ID columns
    ID_PATTERNS = [
        r'^id$', r'^_id$', r'^uuid$', r'^guid$',
        r'.*_id$', r'^id_.*', r'.*_key$', r'^key_.*',
        r'^pk$', r'^primary_key$', r'^record_id$',
        r'^row_id$', r'^index$', r'^idx$'
    ]

    # Patterns that suggest username/email columns
    USERNAME_PATTERNS = [
        r'^username$', r'^user_name$', r'^login$', r'^handle$',
        r'^email$', r'^e_mail$', r'^mail$', r'^user_email$',
        r'^account$', r'^account_name$', r'^display_name$'
    ]

    # Patterns that suggest free-text columns
    FREETEXT_PATTERNS = [
        r'^description$', r'^desc$', r'^text$', r'^content$',
        r'^comment$', r'^review$', r'^feedback$', r'^notes$',
        r'^message$', r'^body$', r'^summary$', r'^details$',
        r'^bio$', r'^about$', r'^profile$', r'^story$'
    ]

    # High cardinality thresholds
    HIGH_CARDINALITY_THRESHOLD = 1000
    MEDIUM_CARDINALITY_THRESHOLD = 100
    LOW_CARDINALITY_THRESHOLD = 20

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.high_cardinality_threshold = self.config.get(
            'high_cardinality_threshold', self.HIGH_CARDINALITY_THRESHOLD
        )
        self.medium_cardinality_threshold = self.config.get(
            'medium_cardinality_threshold', self.MEDIUM_CARDINALITY_THRESHOLD
        )
        self.low_cardinality_threshold = self.config.get(
            'low_cardinality_threshold', self.LOW_CARDINALITY_THRESHOLD
        )

    def infer_target_column(self, df: pd.DataFrame,
                           target_hint: Optional[str] = None) -> Tuple[str, TargetValidationResult]:
        """
        Infer the best target column if not specified.

        Args:
            df: Input dataframe
            target_hint: Optional user-provided target column name

        Returns:
            Tuple of (column_name, validation_result)
        """
        if target_hint and target_hint in df.columns:
            return target_hint, self.validate_target_column(df, target_hint)

        # Score all columns for target suitability
        candidates = []
        for col in df.columns:
            score, result = self._score_column_as_target(df, col)
            if score > 0:
                candidates.append((score, col, result))

        if not candidates:
            # No good candidates found
            issues = [ValidationIssue(
                severity=ValidationSeverity.ERROR,
                code="NO_TARGET_FOUND",
                message="Could not automatically infer a suitable target column",
                suggestion="Please specify the target column explicitly using the 'target' parameter"
            )]
            return "", TargetValidationResult(
                column_name="",
                target_type=TargetType.UNKNOWN,
                cardinality=0,
                total_rows=len(df),
                null_count=0,
                null_percentage=0.0,
                issues=issues
            )

        # Sort by score (highest first)
        candidates.sort(key=lambda x: x[0], reverse=True)
        best_col = candidates[0][1]
        best_result = candidates[0][2]

        logger.info(f"Auto-inferred target column: {best_col} (Score: {candidates[0][0]})")
        return best_col, best_result

    def validate_target_column(self, df: pd.DataFrame, col: str) -> TargetValidationResult:
        """Analyzes a specific column and returns a detailed validation report."""
        series = df[col]
        total_rows = len(series)
        null_count = series.isnull().sum()
        null_percentage = (null_count / total_rows) * 100 if total_rows > 0 else 0
        
        # Drop nulls for cardinality analysis
        series_clean = series.dropna()
        cardinality = series_clean.nunique()
        
        target_type = TargetType.UNKNOWN
        issues = []
        
        # 1. Check if Datetime
        if pd.api.types.is_datetime64_any_dtype(series_clean):
            target_type = TargetType.DATETIME
            issues.append(ValidationIssue(
                severity=ValidationSeverity.BLOCKING,
                code="DATETIME_TARGET",
                message=f"Target column '{col}' is a datetime, which cannot be directly classified.",
                suggestion="Extract features like 'year' or 'month' instead."
            ))
            
        # 2. Check Name patterns (ID / Text)
        col_lower = str(col).lower()
        if any(re.match(p, col_lower) for p in self.ID_PATTERNS + self.USERNAME_PATTERNS):
            target_type = TargetType.ID_COLUMN
            issues.append(ValidationIssue(
                severity=ValidationSeverity.BLOCKING,
                code="ID_COLUMN",
                message=f"Column '{col}' looks like an ID or Username.",
                suggestion="IDs cause extreme overfitting. Drop this column."
            ))
            
        elif any(re.match(p, col_lower) for p in self.FREETEXT_PATTERNS):
            target_type = TargetType.FREE_TEXT
            issues.append(ValidationIssue(
                severity=ValidationSeverity.BLOCKING,
                code="FREE_TEXT",
                message=f"Column '{col}' looks like free text.",
                suggestion="Use NLP techniques before passing to standard ML models."
            ))
            
        # 3. Numeric / Classification logic
        elif pd.api.types.is_numeric_dtype(series_clean) and cardinality > self.LOW_CARDINALITY_THRESHOLD:
            target_type = TargetType.REGRESSION
        else:
            # Classification cardinality logic
            if cardinality == 2:
                target_type = TargetType.BINARY
            elif cardinality <= self.LOW_CARDINALITY_THRESHOLD:
                target_type = TargetType.MULTICLASS_LOW
            elif cardinality <= self.MEDIUM_CARDINALITY_THRESHOLD:
                target_type = TargetType.MULTICLASS_MEDIUM
            elif cardinality <= self.HIGH_CARDINALITY_THRESHOLD:
                target_type = TargetType.MULTICLASS_HIGH
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    code="HIGH_CARDINALITY_CLASS",
                    message=f"High multi-class count ({cardinality}).",
                    suggestion="Consider bucketing or grouping minor classes."
                ))
            else:
                target_type = TargetType.HIGH_CARDINALITY
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.BLOCKING,
                    code="EXTREME_CARDINALITY",
                    message=f"Target column '{col}' has {cardinality} unique classes.",
                    suggestion="This will crash memory. Use regression or target encoding."
                ))
                
        # 4. Null Check
        if null_percentage > 0:
            severity = ValidationSeverity.ERROR if null_percentage > 20 else ValidationSeverity.WARNING
            issues.append(ValidationIssue(
                severity=severity,
                code="NULL_TARGETS",
                message=f"Target has {null_percentage:.1f}% missing values.",
                suggestion="Drop rows where the target is missing before training."
            ))

        return TargetValidationResult(
            column_name=col,
            target_type=target_type,
            cardinality=cardinality,
            total_rows=total_rows,
            null_count=null_count,
            null_percentage=null_percentage,
            issues=issues
        )

    def _score_column_as_target(self, df: pd.DataFrame, col: str) -> Tuple[float, TargetValidationResult]:
        """Heuristically score how likely a column is the actual target variable."""
        result = self.validate_target_column(df, col)
        
        # Blockers mean score is 0
        if result.target_type in [TargetType.ID_COLUMN, TargetType.FREE_TEXT, TargetType.DATETIME, TargetType.HIGH_CARDINALITY]:
            return 0.0, result
            
        if result.null_percentage > 50:
            return 0.0, result
            
        score = 10.0
        
        # Boost based on type
        if result.target_type == TargetType.BINARY:
            score += 20.0
        elif result.target_type == TargetType.MULTICLASS_LOW:
            score += 15.0
        elif result.target_type == TargetType.REGRESSION:
            score += 10.0
            
        # Semantic boosts
        col_lower = str(col).lower()
        target_keywords = ['target', 'label', 'class', 'is_', 'has_', 'status', 'result', 'outcome', 'price', 'risk']
        if any(kw in col_lower for kw in target_keywords):
            score += 30.0
            
        # Slight boost for being the very last column (traditional placement)
        if list(df.columns).index(col) == len(df.columns) - 1:
            score += 5.0
            
        return score, result


CANONICAL_TARGET_NAMES = {
    "target",
    "label",
    "y",
    "class",
    "outcome",
    "ground_truth",
}

DOMAIN_TARGET_NAMES = {
    "churn",
    "exited",
    "attrition",
    "fraud",
    "is_fraud",
    "default",
    "survived",
    "diagnosis",
    "clicked",
    "purchased",
    "converted",
    "spam",
    "sentiment",
    "readmitted",
    "diabetes",
    "malignant",
}

EXTRA_IDENTIFIER_NAMES = {
    "iso_code",
    "country_code",
    "postal_code",
    "zip_code",
    "zipcode",
    "sku",
    "ssn",
    "passport",
    "serial",
    "serial_number",
    "tracking_id",
}

DERIVED_NAME_TOKENS = (
    "_pct",
    "_share",
    "_per_capita",
    "_ratio",
    "_change",
    "_diff",
    "_delta",
    "_rate",
    "pct_",
    "share_",
    "ratio_",
    "_per_",
)


def _matches_any_pattern(name: str, patterns: List[str]) -> bool:
    name_lower = str(name).strip().lower()
    return any(re.match(pattern, name_lower) for pattern in patterns)


def _is_identifier_series(df: pd.DataFrame, col: str) -> bool:
    col_lower = str(col).strip().lower()
    if _matches_any_pattern(
        col_lower,
        TargetInferenceEngine.ID_PATTERNS + TargetInferenceEngine.USERNAME_PATTERNS,
    ) or col_lower in EXTRA_IDENTIFIER_NAMES:
        return True

    series = df[col].dropna()
    n = len(series)
    if n < 20:
        return False

    # Continuous floats are measurements, not identifiers.
    if pd.api.types.is_float_dtype(series):
        if not (series % 1 == 0).all():
            return False

    nunique = int(series.nunique())
    uniqueness = nunique / n
    if uniqueness < 0.95:
        return False

    if pd.api.types.is_integer_dtype(series) or (
        pd.api.types.is_numeric_dtype(series) and (series % 1 == 0).all()
    ):
        diffs = series.sort_values().diff().dropna()
        if not diffs.empty and (diffs == 1).mean() >= 0.8:
            return True
        if col_lower.endswith("id") or "code" in col_lower or "num" in col_lower:
            return True

    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        text = series.astype(str).str.strip()
        avg_len = float(text.str.len().mean())
        has_spaces = bool((text.str.contains(r"\s", regex=True)).mean() > 0.2)
        if not has_spaces and avg_len <= 36 and uniqueness >= 0.98:
            return True

    return False


def profile_columns(df: pd.DataFrame) -> Dict[str, Any]:
    """Classify dataset columns into identifiers, timestamps, groups, derived, and usable targets."""
    from backend.agents.leakage_guard import (
        GROUP_COLUMN_NAMES,
        TIME_COLUMN_NAMES,
        _parse_time_series,
    )

    identifiers: List[str] = []
    timestamps: List[str] = []
    groups: List[str] = []
    derived_columns: List[str] = []
    constants: List[str] = []
    all_null: List[str] = []
    free_text: List[str] = []
    usable_targets: List[str] = []

    for col in df.columns:
        series = df[col]
        col_lower = str(col).strip().lower()
        non_null = series.dropna()

        if non_null.empty:
            all_null.append(col)
            continue

        if non_null.nunique() <= 1:
            constants.append(col)
            continue

        is_time = pd.api.types.is_datetime64_any_dtype(series)
        if not is_time and col_lower in TIME_COLUMN_NAMES:
            parsed = _parse_time_series(series, col_lower)
            if parsed.notna().any() and parsed.dropna().nunique() > 1:
                is_time = True
        if is_time:
            timestamps.append(col)
            continue

        if _is_identifier_series(df, col):
            identifiers.append(col)
            # An identifier like patient_id or iso_code can still serve as a group key if repeated
            if 3 <= non_null.nunique() < len(non_null) and (len(non_null) / non_null.nunique()) >= 1.5:
                groups.append(col)
            continue

        is_group = False
        if col_lower in GROUP_COLUMN_NAMES or col_lower.endswith("_id"):
            if not (pd.api.types.is_float_dtype(series) and not (non_null % 1 == 0).all()):
                n_groups = int(non_null.nunique())
                if 3 <= n_groups < len(non_null) and (len(non_null) / n_groups) >= 1.5:
                    is_group = True
                    groups.append(col)

        is_text = _matches_any_pattern(col_lower, TargetInferenceEngine.FREETEXT_PATTERNS)
        if not is_text and (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            text = non_null.astype(str).str.strip()
            avg_words = float(text.str.split().str.len().mean())
            if avg_words >= 5.0 and (non_null.nunique() / len(non_null)) >= 0.5:
                is_text = True
        if is_text:
            free_text.append(col)
            continue

        if any(token in col_lower for token in DERIVED_NAME_TOKENS):
            derived_columns.append(col)

        if not is_group:
            usable_targets.append(col)

    return {
        "identifiers": identifiers,
        "timestamps": timestamps,
        "groups": groups,
        "derived_columns": derived_columns,
        "constants": constants,
        "all_null": all_null,
        "free_text": free_text,
        "usable_targets": usable_targets,
    }


def infer_task_type(series: pd.Series) -> str:
    """Detect whether a target series represents classification or regression."""
    y = series.dropna()
    if y.empty:
        return "classification"
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "classification"

    numeric_target = pd.to_numeric(y, errors="coerce").dropna()
    if numeric_target.empty:
        return "classification"

    nunique = int(numeric_target.nunique())
    if nunique <= 2:
        return "classification"

    is_int_like = bool(np.allclose(numeric_target, np.round(numeric_target), equal_nan=True))
    if (
        is_int_like
        and nunique <= 20
        and nunique <= max(2, int(0.35 * len(numeric_target)))
        and float(numeric_target.min()) >= 0.0
    ):
        return "classification"
    return "regression"


def _match_columns_in_goal(columns: List[str], goal: str) -> List[str]:
    """Match column names explicitly referenced in a user goal string."""
    if not goal or not str(goal).strip():
        return []
    goal_norm = str(goal).strip()
    matches: List[str] = []
    for col in sorted(columns, key=lambda c: len(str(c)), reverse=True):
        col_str = str(col)
        # Skip matches that are already subsumed by a longer matched column name
        if any(col_str.lower() in existing.lower() for existing in matches):
            continue
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(col_str)}(?![A-Za-z0-9_])"
        if re.search(pattern, goal_norm, flags=re.IGNORECASE):
            matches.append(col_str)
            continue
        spaced = col_str.replace("_", " ")
        if spaced != col_str:
            spaced_pattern = rf"(?<![A-Za-z0-9_]){re.escape(spaced)}(?![A-Za-z0-9_])"
            if re.search(spaced_pattern, goal_norm, flags=re.IGNORECASE):
                matches.append(col_str)
    return matches


def resolve_target_selection(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    goal: Optional[str] = None,
    confirm_target: bool = False,
) -> Dict[str, Any]:
    """Select a prediction target transparently without blindly picking columns[-1]."""
    del confirm_target  # Reserved for future interactive confirmation hooks
    roles = profile_columns(df)
    usable = roles["usable_targets"]

    def _usable_feature_count(candidate: str) -> int:
        blocked = set(roles["identifiers"]) | set(roles["timestamps"]) | set(roles["constants"]) | set(roles["all_null"])
        return sum(1 for c in df.columns if c != candidate and c not in blocked)

    # 1. Explicit target column requested by caller
    if target_col is not None and str(target_col).strip() != "":
        resolved = None
        if target_col in df.columns:
            resolved = target_col
        else:
            ci_matches = [c for c in df.columns if str(c).lower() == str(target_col).strip().lower()]
            if len(ci_matches) == 1:
                resolved = ci_matches[0]
        if resolved is None:
            return {
                "status": "invalid",
                "target_col": None,
                "task_type": None,
                "rationale": f"Explicit target '{target_col}' was not found in dataset columns.",
                "requires_confirmation": False,
                "candidates": usable[:10],
                "column_roles": roles,
            }
        if resolved in roles["all_null"] or resolved in roles["constants"]:
            return {
                "status": "invalid",
                "target_col": None,
                "task_type": None,
                "rationale": f"Explicit target '{resolved}' is constant or all-null and cannot be modeled.",
                "requires_confirmation": False,
                "candidates": usable[:10],
                "column_roles": roles,
            }
        if resolved in roles["identifiers"] or resolved in roles["timestamps"]:
            return {
                "status": "invalid",
                "target_col": None,
                "task_type": None,
                "rationale": f"Explicit target '{resolved}' appears to be an identifier or timestamp column.",
                "requires_confirmation": False,
                "candidates": usable[:10],
                "column_roles": roles,
            }
        if _usable_feature_count(resolved) == 0:
            return {
                "status": "no_target",
                "target_col": None,
                "task_type": None,
                "rationale": f"Target '{resolved}' has no remaining non-identifier, non-timestamp features.",
                "requires_confirmation": False,
                "candidates": [],
                "column_roles": roles,
            }
        task_type = infer_task_type(df[resolved])
        return {
            "status": "selected",
            "target_col": resolved,
            "task_type": task_type,
            "rationale": f"Explicitly specified target column '{resolved}' ({task_type}).",
            "requires_confirmation": False,
            "candidates": [resolved],
            "column_roles": roles,
        }

    # 2. Check goal text for explicit column references
    if goal:
        goal_matches = [c for c in _match_columns_in_goal(usable, goal) if _usable_feature_count(c) > 0]
        if len(goal_matches) == 1:
            chosen = goal_matches[0]
            task_type = infer_task_type(df[chosen])
            return {
                "status": "selected",
                "target_col": chosen,
                "task_type": task_type,
                "rationale": f"Selected target '{chosen}' referenced in analysis goal ({task_type}).",
                "requires_confirmation": False,
                "candidates": [chosen],
                "column_roles": roles,
            }
        if len(goal_matches) > 1:
            return {
                "status": "ambiguous",
                "target_col": None,
                "task_type": None,
                "rationale": (
                    f"Analysis goal references multiple candidate targets ({', '.join(goal_matches[:5])}). "
                    "User confirmation is required before training predictive models."
                ),
                "requires_confirmation": True,
                "candidates": goal_matches[:10],
                "column_roles": roles,
            }

    # 3. Automatic inference without blindly picking the last column
    viable = [c for c in usable if _usable_feature_count(c) > 0]
    if not viable:
        return {
            "status": "no_target",
            "target_col": None,
            "task_type": None,
            "rationale": "Dataset contains no meaningful prediction target with usable input features; performing EDA only.",
            "requires_confirmation": False,
            "candidates": [],
            "column_roles": roles,
        }

    canonical_matches = [c for c in viable if str(c).strip().lower() in CANONICAL_TARGET_NAMES]
    if len(canonical_matches) == 1:
        chosen = canonical_matches[0]
        task_type = infer_task_type(df[chosen])
        return {
            "status": "selected",
            "target_col": chosen,
            "task_type": task_type,
            "rationale": f"Selected canonical target column '{chosen}' ({task_type}).",
            "requires_confirmation": False,
            "candidates": [chosen],
            "column_roles": roles,
        }

    if len(viable) <= 30:
        domain_matches = [c for c in viable if str(c).strip().lower() in DOMAIN_TARGET_NAMES]
        if len(domain_matches) == 1:
            chosen = domain_matches[0]
            task_type = infer_task_type(df[chosen])
            return {
                "status": "selected",
                "target_col": chosen,
                "task_type": task_type,
                "rationale": f"Selected unambiguous domain target column '{chosen}' ({task_type}).",
                "requires_confirmation": False,
                "candidates": [chosen],
                "column_roles": roles,
            }

    # Otherwise target is genuinely ambiguous (e.g., wide multi-metric datasets like OWID)
    non_derived = [c for c in viable if c not in roles["derived_columns"]]
    ranked_candidates = (non_derived + [c for c in viable if c in roles["derived_columns"]])[:10]
    return {
        "status": "ambiguous",
        "target_col": None,
        "task_type": None,
        "rationale": (
            f"Target column is ambiguous across {len(viable)} candidate column(s) "
            f"(top candidates: {', '.join(ranked_candidates[:5])}). "
            "Specify --target to train predictive models; performing EDA only."
        ),
        "requires_confirmation": True,
        "candidates": ranked_candidates,
        "column_roles": roles,
    }


def _target_stem_tokens(target_col: str) -> set:
    stop = {"pct", "twh", "kwh", "per", "capita", "total", "annual", "change", "share", "rate", "value"}
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", str(target_col).lower()) if tok and tok not in stop and len(tok) > 2]
    return set(tokens)


def detect_feature_leakage(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_col: str,
    is_classification: bool,
    column_roles: Optional[Dict[str, List[str]]] = None,
    time_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect training split only for identifiers, timestamps, derived features, high correlations, and direct target leakage."""
    roles = column_roles or {}
    identifier_set = set(roles.get("identifiers", []))
    timestamp_set = set(roles.get("timestamps", []))
    if time_col:
        timestamp_set.add(time_col)
    derived_set = set(roles.get("derived_columns", []))

    direct_leakage: List[Dict[str, Any]] = []
    suspicious_correlations: List[Dict[str, Any]] = []
    derived_features: List[str] = []
    excluded_identifiers: List[str] = []
    excluded_temporal: List[str] = []
    alerts: List[str] = []

    y_numeric = pd.to_numeric(y_train, errors="coerce") if not is_classification or pd.api.types.is_numeric_dtype(y_train) else None
    target_tokens = _target_stem_tokens(target_col)
    target_lower = str(target_col).strip().lower()

    for col in X_train.columns:
        if col in timestamp_set:
            excluded_temporal.append(col)
            continue
        if col in identifier_set or _is_identifier_series(X_train, col):
            excluded_identifiers.append(col)
            continue

        col_lower = str(col).strip().lower()
        series = X_train[col]
        is_name_derived = (
            col in derived_set
            or (
                target_lower in col_lower
                and col_lower != target_lower
            )
            or (
                len(target_tokens) >= 2
                and len(target_tokens.intersection(_target_stem_tokens(col))) >= 2
            )
        )
        if is_name_derived:
            derived_features.append(col)

        is_leak_name = (
            target_lower in col_lower
            or "leak" in col_lower
            or "ground_truth" in col_lower
            or col_lower.startswith("actual_")
        )

        # Numeric correlation / direct copy checks
        if pd.api.types.is_numeric_dtype(series) and y_numeric is not None:
            pair = pd.DataFrame({"x": pd.to_numeric(series, errors="coerce"), "y": y_numeric}).replace([np.inf, -np.inf], np.nan).dropna()
            if len(pair) >= 4 and pair["x"].nunique() > 1 and pair["y"].nunique() > 1:
                corr = float(pair["x"].corr(pair["y"]))
                abs_corr = abs(corr) if np.isfinite(corr) else 0.0
                exact_match = float((np.isclose(pair["x"], pair["y"], rtol=1e-6, atol=1e-8)).mean())
                if exact_match >= 0.999 or abs_corr >= 0.999 or (is_leak_name and abs_corr >= 0.98):
                    reason = "exact_target_copy" if exact_match >= 0.999 else "near_deterministic_correlation"
                    direct_leakage.append({
                        "feature": col,
                        "correlation": corr,
                        "reason": reason,
                    })
                    continue
                if abs_corr >= 0.90:
                    suspicious_correlations.append({
                        "feature": col,
                        "correlation": corr,
                        "abs_correlation": abs_corr,
                        "risk": "high" if abs_corr >= 0.95 else "elevated",
                    })
                    continue

        # Categorical / string direct target leakage check (bijection / deterministic mapping)
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            pair = pd.DataFrame({"x": series, "y": y_train}).dropna()
            if len(pair) >= 4 and pair["x"].nunique() >= 2 and pair["y"].nunique() >= 2:
                # Purity: for each feature category, fraction matching its modal target value
                grouped = pair.groupby("x", observed=True)["y"].agg(lambda s: s.value_counts().iloc[0])
                purity = float(grouped.sum() / len(pair))
                n_cat = int(pair["x"].nunique())
                if purity >= 0.999 and n_cat <= max(20, int(pair["y"].nunique()) * 3) and n_cat < len(pair) * 0.5:
                    direct_leakage.append({
                        "feature": col,
                        "correlation": None,
                        "reason": "deterministic_target_mapping",
                    })
                    continue

    direct_names = [item["feature"] for item in direct_leakage]
    excluded_features = list(dict.fromkeys(excluded_temporal + excluded_identifiers + direct_names))

    if excluded_identifiers:
        alerts.append(f"Excluded identifier feature(s) from modeling: {', '.join(excluded_identifiers)}.")
    if direct_names:
        alerts.append(
            f"Direct target leakage detected and excluded: {', '.join(direct_names)}."
        )
    if suspicious_correlations:
        top_corr_str = ", ".join(
            f"{item['feature']} (r={item['correlation']:.3f})"
            for item in sorted(suspicious_correlations, key=lambda d: d["abs_correlation"], reverse=True)[:5]
        )
        alerts.append(
            f"Suspiciously high target-feature correlation detected (review for leakage/collinearity): {top_corr_str}."
        )
    if derived_features:
        alerts.append(
            f"Potential derived/collinear feature(s) detected: {', '.join(derived_features[:8])}."
        )

    return {
        "direct_leakage_detected": bool(direct_names),
        "direct_leakage_features": direct_leakage,
        "suspicious_correlations": sorted(suspicious_correlations, key=lambda d: d["abs_correlation"], reverse=True),
        "derived_features": derived_features,
        "excluded_identifier_features": excluded_identifiers,
        "excluded_temporal_features": excluded_temporal,
        "excluded_features": excluded_features,
        "alerts": alerts,
    }
