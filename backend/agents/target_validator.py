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
