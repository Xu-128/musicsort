#!/usr/bin/env python3
"""Train improved Bayes-family baselines and generate experiment artifacts."""

from bayes_analysis_utils import (
    build_feature_spaces,
    configure_matplotlib_fonts,
    ensure_dirs,
    generate_all_topic_figures,
    generate_markdown_report,
    generate_html_report,
    load_train_test_features,
    print_final_summary,
    repository_health_warnings,
    save_assumption_metrics,
    compute_covariance_dependency_metrics,
    train_and_evaluate_models,
    update_claude_md,
    update_readme,
    write_markdown_report,
)


def main() -> None:
    ensure_dirs()
    warnings_list = repository_health_warnings()
    configure_matplotlib_fonts()

    X_train, y_train, _train_paths, X_test, y_test, test_paths = load_train_test_features()

    spaces, pca_info = build_feature_spaces(X_train, X_test)
    metrics_df = compute_covariance_dependency_metrics(spaces, y_train, pca_info)
    save_assumption_metrics(metrics_df)

    comparison_df, predictions = train_and_evaluate_models(X_train, y_train, X_test, y_test, test_paths)
    fig_paths = generate_all_topic_figures(
        metrics_df,
        comparison_df,
        predictions,
        spaces=spaces,
        y_train=y_train,
        pca_info=pca_info,
    )

    md_content = generate_markdown_report(metrics_df, comparison_df, predictions, fig_paths, warnings_list)
    write_markdown_report(md_content)
    generate_html_report(md_content)
    update_readme()
    update_claude_md()
    print_final_summary(fig_paths, comparison_df=comparison_df, metrics_df=metrics_df)


if __name__ == "__main__":
    main()

