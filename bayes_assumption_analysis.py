#!/usr/bin/env python3
"""Compute Bayes conditional-independence assumption metrics and figures."""

from bayes_analysis_utils import (
    configure_matplotlib_fonts,
    ensure_dirs,
    generate_assumption_figures,
    load_train_test_features,
    print_final_summary,
    repository_health_warnings,
)


def main() -> None:
    ensure_dirs()
    repository_health_warnings()
    configure_matplotlib_fonts()
    X_train, y_train, _train_paths, X_test, _y_test, _test_paths = load_train_test_features()
    metrics_df, fig_paths, _pca_info = generate_assumption_figures(X_train, y_train, X_test)
    print_final_summary(fig_paths, metrics_df=metrics_df)


if __name__ == "__main__":
    main()

