#!/usr/bin/env python3
"""
Generate Comprehensive Training Report from Production Experiment Results

This script analyzes experiment results from specified directories and generates
a comprehensive training report with test set accuracy (not just validation).

Usage:
    python scripts/generate_training_report.py --results-dir results --output reports/comprehensive_training_report.md
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


class ExperimentData:
    """Container for experiment data."""

    def __init__(self, experiment_dir: Path):
        self.experiment_dir = experiment_dir
        self.experiment_name = experiment_dir.parent.name
        self.timestamp = experiment_dir.name

        # Load experiment data
        self.experiment_summary = self._load_json("experiment_summary.json")
        self.evaluation_report = self._load_json("evaluation/evaluation_report.json")
        self.training_history = self._load_json("training_history.json")

    def _load_json(self, relative_path: str) -> Dict:
        """Load JSON file from experiment directory."""
        file_path = self.experiment_dir / relative_path
        if file_path.exists():
            with open(file_path, 'r') as f:
                return json.load(f)
        return {}

    @property
    def model_name(self) -> str:
        return self.experiment_summary.get("model", {}).get("name", "Unknown")

    @property
    def parameters(self) -> int:
        return self.experiment_summary.get("model", {}).get("parameters", 0)

    @property
    def test_accuracy(self) -> float:
        return self.evaluation_report.get("metrics", {}).get("accuracy", {}).get("test_accuracy", 0.0)

    @property
    def test_top5_accuracy(self) -> float:
        return self.evaluation_report.get("metrics", {}).get("accuracy", {}).get("test_top5_accuracy", 0.0)

    @property
    def test_loss(self) -> float:
        return self.evaluation_report.get("metrics", {}).get("accuracy", {}).get("test_loss", 0.0)

    @property
    def val_accuracy(self) -> float:
        return self.experiment_summary.get("results", {}).get("best_val_accuracy", 0.0)

    @property
    def val_top5_accuracy(self) -> float:
        return self.experiment_summary.get("results", {}).get("final_val_top5_accuracy", 0.0)

    @property
    def val_loss(self) -> float:
        return self.experiment_summary.get("results", {}).get("val_loss", 0.0)

    @property
    def train_accuracy(self) -> float:
        return self.experiment_summary.get("results", {}).get("final_train_accuracy", 0.0)

    @property
    def training_time_hours(self) -> float:
        return self.experiment_summary.get("training", {}).get("training_time_hours", 0.0)

    @property
    def epochs_trained(self) -> int:
        return self.experiment_summary.get("training", {}).get("epochs_trained", 0)

    @property
    def batch_size(self) -> int:
        return self.experiment_summary.get("dataset", {}).get("batch_size", 0)

    @property
    def optimizer(self) -> str:
        return self.experiment_summary.get("training", {}).get("optimizer", "Unknown")

    @property
    def learning_rate(self) -> float:
        return self.experiment_summary.get("training", {}).get("initial_lr", 0.0)

    @property
    def description(self) -> str:
        return self.experiment_summary.get("experiment", {}).get("description", "No description")

    @property
    def input_shape(self) -> List[int]:
        return self.experiment_summary.get("model", {}).get("input_shape", [])

    @property
    def inference_time_ms(self) -> float:
        return self.evaluation_report.get("metrics", {}).get("timing", {}).get("mean_time_ms", 0.0)

    @property
    def per_class_metrics(self) -> Dict:
        return self.evaluation_report.get("metrics", {}).get("per_class", {})

    @property
    def augmentation_config(self) -> Dict:
        return self.experiment_summary.get("dataset", {}).get("augmentation", {})


class TrainingReportGenerator:
    """Generate comprehensive training reports from experiment results."""

    def __init__(self, results_dir: Path, output_path: Path):
        self.results_dir = results_dir
        self.output_path = output_path
        self.experiments: List[ExperimentData] = []

    def load_experiments(self, experiment_paths: List[str]) -> None:
        """Load experiment data from specified paths."""
        print(f"Loading experiments from {len(experiment_paths)} directories...")

        for exp_path in experiment_paths:
            # Parse the experiment path to get experiment_name and timestamp
            parts = exp_path.split('/')
            if len(parts) == 2:
                experiment_name, timestamp = parts
            else:
                print(f"  ⚠️  Invalid path format: {exp_path}")
                continue

            full_path = self.results_dir / experiment_name / timestamp

            if not full_path.exists():
                print(f"  ⚠️  Directory not found: {full_path}")
                continue

            try:
                experiment = ExperimentData(full_path)
                self.experiments.append(experiment)
                print(f"  ✅ Loaded: {experiment.experiment_name} ({experiment.timestamp})")
            except Exception as e:
                print(f"  ❌ Failed to load {exp_path}: {e}")

        print(f"\n✅ Successfully loaded {len(self.experiments)} experiments")

    def generate_report(self) -> None:
        """Generate comprehensive training report."""
        if not self.experiments:
            print("❌ No experiments loaded. Cannot generate report.")
            return

        print(f"\nGenerating comprehensive training report...")

        # Sort experiments by test accuracy (descending)
        sorted_experiments = sorted(self.experiments, key=lambda x: x.test_accuracy, reverse=True)

        # Generate markdown report
        report_content = self._generate_markdown_report(sorted_experiments)

        # Save report
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, 'w') as f:
            f.write(report_content)

        print(f"✅ Report saved to: {self.output_path}")

        # Print summary
        self._print_summary(sorted_experiments)

    def _generate_markdown_report(self, experiments: List[ExperimentData]) -> str:
        """Generate markdown content for the report."""

        # Header
        report = [
            "# Comprehensive Training Report",
            "",
            f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Total Experiments**: {len(experiments)}",
            f"**Evaluation Metric**: Test Set Accuracy (unseen data)",
            "",
        ]

        # Summary table
        report.extend(self._generate_summary_table(experiments))

        # Detailed experiment reports
        report.extend(self._generate_detailed_reports(experiments))

        # Statistics summary
        report.extend(self._generate_statistics_summary(experiments))

        # Best model analysis
        report.extend(self._generate_best_model_analysis(experiments))

        return "\n".join(report)

    def _generate_summary_table(self, experiments: List[ExperimentData]) -> List[str]:
        """Generate summary table of all experiments."""
        table = [
            "## 📊 Model Comparison Summary",
            "",
            "| Experiment | Model | Params (M) | Test Acc | Test Top-5 | Val Acc | Training Time | Inference (ms) |",
            "|------------|-------|------------|----------|------------|---------|---------------|----------------|",
        ]

        for exp in experiments:
            row = (
                f"| {exp.experiment_name} | {exp.model_name} | "
                f"{exp.parameters/1e6:.1f} | {exp.test_accuracy*100:.2f}% | "
                f"{exp.test_top5_accuracy*100:.2f}% | {exp.val_accuracy*100:.2f}% | "
                f"{self._format_time(exp.training_time_hours)} | {exp.inference_time_ms:.1f} |"
            )
            table.append(row)

        table.extend(["", ""])
        return table

    def _generate_detailed_reports(self, experiments: List[ExperimentData]) -> List[str]:
        """Generate detailed reports for each experiment."""
        reports = ["## 📝 Detailed Experiment Reports", ""]

        for i, exp in enumerate(experiments, 1):
            reports.extend([
                f"### {i}. {exp.experiment_name}",
                "",
                f"**Timestamp**: {exp.timestamp}",
                f"**Path**: `results/{exp.experiment_name}/{exp.timestamp}`",
                f"**Description**: {exp.description}",
                "",
                "#### Model Architecture",
                "",
                f"- **Model**: {exp.model_name}",
                f"- **Classes**: {exp.experiment_summary.get('model', {}).get('num_classes', 200)}",
                f"- **Parameters**: {exp.parameters:,}",
                f"- **Input Shape**: {exp.input_shape}",
                "",
                "#### Training Configuration",
                "",
                f"- **Optimizer**: {exp.optimizer}",
                f"- **Learning Rate**: {exp.learning_rate}",
                f"- **Batch Size**: {exp.batch_size}",
                f"- **Epochs**: {exp.epochs_trained}",
                f"- **Weight Decay**: {exp.experiment_summary.get('training', {}).get('weight_decay', 0.0)}",
                f"- **Training Time**: {self._format_time(exp.training_time_hours)}",
                "",
                "#### Performance Metrics",
                "",
                f"- **Test Loss**: {exp.test_loss:.4f}",
                f"- **Test Accuracy**: {exp.test_accuracy*100:.2f}%",
                f"- **Test Top-5 Accuracy**: {exp.test_top5_accuracy*100:.2f}%",
                f"- **Validation Accuracy**: {exp.val_accuracy*100:.2f}%",
                f"- **Validation Top-5 Accuracy**: {exp.val_top5_accuracy*100:.2f}%",
                f"- **Training Accuracy**: {exp.train_accuracy*100:.2f}%",
                "",
                "#### Per-Class Performance",
                "",
                f"- **Mean Class Accuracy**: {exp.per_class_metrics.get('mean_accuracy', 0)*100:.2f}%",
                f"- **Best Class Accuracy**: {exp.per_class_metrics.get('best_accuracy', 0)*100:.2f}%",
                f"- **Worst Class Accuracy**: {exp.per_class_metrics.get('worst_accuracy', 0)*100:.2f}%",
                f"- **Std Class Accuracy**: {exp.per_class_metrics.get('std_accuracy', 0):.3f}",
                "",
                "#### Inference Performance",
                "",
                f"- **Mean Inference Time**: {exp.inference_time_ms:.2f} ms",
                f"- **Median Inference Time**: {exp.evaluation_report.get('metrics', {}).get('timing', {}).get('median_time_ms', 0):.2f} ms",
                f"- **Time per Image**: {exp.evaluation_report.get('metrics', {}).get('timing', {}).get('time_per_image_ms', 0):.3f} ms",
                "",
                "---",
                "",
            ])

        return reports

    def _generate_statistics_summary(self, experiments: List[ExperimentData]) -> List[str]:
        """Generate statistics summary across all experiments."""

        total_training_time = sum(exp.training_time_hours for exp in experiments)
        total_parameters = sum(exp.parameters for exp in experiments)
        test_accuracies = [exp.test_accuracy for exp in experiments]
        val_accuracies = [exp.val_accuracy for exp in experiments]

        stats = [
            "## 📈 Statistics Summary",
            "",
            f"- **Total Training Time**: {self._format_time(total_training_time)}",
            f"- **Total Model Parameters**: {total_parameters/1e6:.1f}M (across all experiments)",
            f"- **Best Test Accuracy**: {max(test_accuracies)*100:.2f}%",
            f"- **Average Test Accuracy**: {sum(test_accuracies)/len(test_accuracies)*100:.2f}%",
            f"- **Test Accuracy Range**: {min(test_accuracies)*100:.2f}% - {max(test_accuracies)*100:.2f}%",
            f"- **Best Validation Accuracy**: {max(val_accuracies)*100:.2f}%",
            f"- **Average Validation Accuracy**: {sum(val_accuracies)/len(val_accuracies)*100:.2f}%",
            "",
        ]

        return stats

    def _generate_best_model_analysis(self, experiments: List[ExperimentData]) -> List[str]:
        """Generate analysis of the best performing model."""

        best_exp = max(experiments, key=lambda x: x.test_accuracy)

        analysis = [
            "## 🏆 Best Model Analysis",
            "",
            f"**Experiment**: {best_exp.experiment_name}",
            f"**Model**: {best_exp.model_name}",
            f"**Test Accuracy**: {best_exp.test_accuracy*100:.2f}% (unseen data)",
            f"**Test Top-5 Accuracy**: {best_exp.test_top5_accuracy*100:.2f}%",
            f"**Parameters**: {best_exp.parameters/1e6:.1f}M",
            f"**Training Time**: {self._format_time(best_exp.training_time_hours)}",
            f"**Inference Time**: {best_exp.inference_time_ms:.1f}ms",
            "",
            "### Key Strengths:",
            f"- Highest test accuracy on unseen data: {best_exp.test_accuracy*100:.2f}%",
            f"- Efficient inference: {best_exp.inference_time_ms:.1f}ms per batch",
            f"- Good generalization: Test accuracy close to validation ({abs(best_exp.test_accuracy - best_exp.val_accuracy)*100:.2f}% difference)",
            "",
        ]

        return analysis

    def _format_time(self, hours: float) -> str:
        """Format time in hours to human readable format."""
        if hours < 1:
            return f"{hours*60:.0f}m"
        else:
            return f"{hours:.2f}h"

    def _print_summary(self, experiments: List[ExperimentData]) -> None:
        """Print a summary of the results."""
        print("\n" + "="*80)
        print("TRAINING REPORT SUMMARY")
        print("="*80)

        print(f"\n📊 Top 3 Models by Test Accuracy:")
        for i, exp in enumerate(experiments[:3], 1):
            print(f"  {i}. {exp.model_name} ({exp.experiment_name}): {exp.test_accuracy*100:.2f}%")

        best_exp = experiments[0]
        print(f"\n🏆 Best Model: {best_exp.model_name}")
        print(f"   Test Accuracy: {best_exp.test_accuracy*100:.2f}%")
        print(f"   Parameters: {best_exp.parameters/1e6:.1f}M")
        print(f"   Training Time: {self._format_time(best_exp.training_time_hours)}")
        print(f"   Inference Time: {best_exp.inference_time_ms:.1f}ms")

        print("\n" + "="*80)


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Generate comprehensive training report from experiment results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate report from default experiments
  python scripts/generate_training_report.py

  # Generate report with custom paths
  python scripts/generate_training_report.py --results-dir results --output reports/my_report.md
        """
    )

    parser.add_argument(
        '--results-dir',
        type=str,
        default='./results',
        help='Directory containing experiment results (default: ./results)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='./reports/comprehensive_training_report.md',
        help='Output path for the report (default: ./reports/comprehensive_training_report.md)'
    )

    parser.add_argument(
        '--experiments',
        nargs='+',
        default=[
            'exp_full_resnet18_200classes_production/20251012-072612',
            'exp_full_resnet34_200classes_production/20251012-091804',
            'exp_full_resnet50_200classes_production/20251011-191847',
            'exp_vit_tiny8_200classes_production/20251012-140928'
        ],
        help='Specific experiment directories to include'
    )

    args = parser.parse_args()

    # Initialize report generator
    generator = TrainingReportGenerator(
        results_dir=Path(args.results_dir),
        output_path=Path(args.output)
    )

    # Load experiments and generate report
    generator.load_experiments(args.experiments)
    generator.generate_report()


if __name__ == "__main__":
    main()