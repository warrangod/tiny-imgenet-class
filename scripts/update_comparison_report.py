#!/usr/bin/env python3
"""
Update Comparison Report with Training Time

This script reads the experiment_results.json file and regenerates the comparison_report.txt
to include the missing training time column that was available in the data but not displayed.

Usage:
    python scripts/update_comparison_report.py
"""

import json
from pathlib import Path


def load_experiment_results(results_file: Path) -> list:
    """Load experiment results from JSON file."""
    if not results_file.exists():
        raise FileNotFoundError(f"Results file not found: {results_file}")

    with open(results_file, 'r') as f:
        results = json.load(f)

    return results


def generate_comparison_report_with_training_time(results: list, report_file: Path):
    """Generate comparison report with training time column included."""

    # Sort by test accuracy (primary metric for model selection)
    sorted_results = sorted(results, key=lambda x: x.get('test_accuracy', x['best_val_accuracy']), reverse=True)

    # Create report with training time column
    report_content = []
    report_content.append("EXPERIMENT COMPARISON REPORT")
    report_content.append("=" * 80)
    report_content.append("")

    # Updated header with training time
    header = f"{'Model':<20} {'Params (M)':<12} {'Test Acc':<10} {'Val Acc':<10} {'Top-5':<10} {'Train (hrs)':<12} {'Infer (ms)':<12}"
    report_content.append(header)
    report_content.append("-" * 80)

    # Add each experiment result
    for result in sorted_results:
        model = result['model_name']
        params = result['parameters'] / 1e6
        test_acc = result.get('test_accuracy', 0) * 100
        val_acc = result['best_val_accuracy'] * 100
        top5 = result.get('test_top5_accuracy', result['final_val_top5']) * 100
        train_time = result.get('training_time_hours', 0)
        infer_time = result['inference_time_ms']

        # Format inference time
        if isinstance(infer_time, str):
            infer_time_formatted = infer_time
        else:
            infer_time_formatted = f"{infer_time:.2f}"

        # Format training time
        if train_time > 0:
            train_time_formatted = f"{train_time:.3f}"
        else:
            train_time_formatted = "N/A"

        line = f"{model:<20} {params:<12.2f} {test_acc:<10.2f} {val_acc:<10.2f} {top5:<10.2f} {train_time_formatted:<12} {infer_time_formatted:<12}"
        report_content.append(line)

    report_content.append("")
    report_content.append("=" * 80)
    report_content.append("WINNER: Best accuracy-efficiency trade-off")
    report_content.append("=" * 80)

    # Find winner (based on TEST accuracy)
    winner = sorted_results[0]
    report_content.append("")
    report_content.append(f"Model: {winner['model_name']}")
    report_content.append(f"Test Accuracy: {winner.get('test_accuracy', 0)*100:.2f}% (unseen data)")
    report_content.append(f"Best Val Accuracy: {winner['best_val_accuracy']*100:.2f}%")
    report_content.append(f"Parameters: {winner['parameters']/1e6:.2f}M")
    report_content.append(f"Training Time: {winner.get('training_time_hours', 0):.3f} hours")

    if winner['inference_time_ms'] != 'N/A':
        report_content.append(f"Inference time: {winner['inference_time_ms']:.2f}ms")

    report_content.append("")
    report_content.append(f"Description: {winner['description']}")

    # Write report to file
    report_content_str = "\n".join(report_content)

    with open(report_file, 'w') as f:
        f.write(report_content_str)

    return report_content_str


def main():
    """Main execution function."""

    # File paths
    results_file = Path('./experiments/logs/experiment_results.json')
    report_file = Path('./experiments/logs/comparison_report.txt')

    # Load existing results
    print("Loading experiment results...")
    results = load_experiment_results(results_file)
    print(f"Found {len(results)} experiments")

    # Generate updated report
    print("Generating updated comparison report with training time...")
    report_content = generate_comparison_report_with_training_time(results, report_file)

    print(f"✅ Updated report saved to: {report_file}")
    print("\n" + "=" * 80)
    print("UPDATED COMPARISON REPORT PREVIEW:")
    print("=" * 80)
    print(report_content)
    print("=" * 80)


if __name__ == "__main__":
    main()