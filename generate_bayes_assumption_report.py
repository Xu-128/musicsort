#!/usr/bin/env python3
"""Generate the standalone Bayes assumption and improvement report."""

from bayes_analysis_utils import generate_report_from_saved_results, load_bayes_model_comparison, load_assumption_metrics, print_final_summary


def main() -> None:
    md_path, html_path, fig_paths = generate_report_from_saved_results()
    comparison_df = load_bayes_model_comparison()
    metrics_df = load_assumption_metrics()
    print_final_summary(fig_paths, comparison_df=comparison_df, metrics_df=metrics_df)
    print(f"\nStandalone report generated: {md_path}")
    if html_path:
        print(f"HTML report generated: {html_path}")


if __name__ == "__main__":
    main()

