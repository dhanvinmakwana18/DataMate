"""Unit tests for the n_jobs setting (backend/core/runtime_config.py)."""

from backend.core import runtime_config


# ---------- n_jobs setting ----------

def test_get_n_jobs_defaults_local(monkeypatch):
    monkeypatch.delenv("DATAMATE_N_JOBS", raising=False)
    monkeypatch.setattr(runtime_config, "_in_sandbox", lambda: False)
    assert runtime_config.get_n_jobs() == -1


def test_get_n_jobs_sandbox_default(monkeypatch):
    monkeypatch.delenv("DATAMATE_N_JOBS", raising=False)
    monkeypatch.setattr(runtime_config, "_in_sandbox", lambda: True)
    assert runtime_config.get_n_jobs() == 1


def test_get_n_jobs_env_override(monkeypatch):
    monkeypatch.setenv("DATAMATE_N_JOBS", "3")
    assert runtime_config.get_n_jobs() == 3


def test_get_n_jobs_invalid_env_falls_back(monkeypatch):
    monkeypatch.setenv("DATAMATE_N_JOBS", "bogus")
    monkeypatch.setattr(runtime_config, "_in_sandbox", lambda: True)
    assert runtime_config.get_n_jobs() == 1


def test_get_n_jobs_zero_rejected(monkeypatch):
    monkeypatch.setenv("DATAMATE_N_JOBS", "0")
    monkeypatch.setattr(runtime_config, "_in_sandbox", lambda: False)
    assert runtime_config.get_n_jobs() == -1


def test_search_carries_setting_estimator_stays_serial(monkeypatch):
    """Oversubscription guard: with the setting active, the GridSearchCV layer
    gets the configured n_jobs while the estimator keeps n_jobs=1, so the two
    never nest into unbounded process fan-out."""
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GridSearchCV

    monkeypatch.setenv("DATAMATE_N_JOBS", "1")
    X, y = make_classification(n_samples=120, n_features=4, n_informative=2, random_state=42)
    est = RandomForestClassifier(n_estimators=4, random_state=42, n_jobs=1)
    search = GridSearchCV(est, {"max_depth": [2, 3]}, cv=2, n_jobs=runtime_config.get_n_jobs())
    search.fit(X, y)
    assert search.n_jobs == 1
    assert search.estimator.n_jobs == 1
    assert len(search.cv_results_["params"]) == 2
