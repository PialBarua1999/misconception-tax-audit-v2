"""Single-command runner on the uploaded master CSV datasets."""

from src import analysis_pipeline, visualize_results


def main() -> None:
    print("1/2 Running psychometric & statistical analysis pipeline on uploaded CSVs...")
    analysis_pipeline.main()
    print("\n2/2 Rendering publication-grade figures (300 DPI)...")
    visualize_results.main()
    print("\n[DONE] Entire Misconception Tax pipeline completed with zero errors.")


if __name__ == "__main__":
    main()
