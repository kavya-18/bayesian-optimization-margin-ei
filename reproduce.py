"""Replay the paired IENG 681 study using the original experiment runner."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
PROBLEMS = ("branin", "hartmann3", "hartmann6", "rastrigin", "ackley")
SEEDS = range(68101, 68121)


def execute(problem, seed, output, *options):
    if output.is_file():
        return
    temporary = output.with_suffix(".csv.tmp")
    subprocess.run(
        [sys.executable, str(ROOT / "run_study.py"), "--problem", problem,
         "--seed", str(seed), "--output", str(temporary), *options],
        check=True,
    )
    temporary.replace(output)


def verify_ablation(destination):
    check = destination / "ablation_check.csv"
    execute("branin", 681, check, "--margin", "0")
    with check.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    fields = ("evaluation", "x1", "x2", "cost", "regret")

    def trajectory(method):
        return [tuple(row[key] for key in fields)
                for row in rows if row["method"] == method]

    standard = trajectory("EI")
    if len(standard) != 50 or standard != trajectory("Margin EI"):
        raise RuntimeError("The zero-margin trajectory did not match standard EI.")
    print("PASS: zero-margin EI matches standard EI at all 50 evaluations.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("replayed_runs"))
    parser.add_argument("--smoke", action="store_true",
                        help="Check the launcher using one seed per benchmark.")
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    main_dir = destination / "results_main"
    sensitivity_dir = destination / "results_sensitivity"
    main_dir.mkdir(parents=True, exist_ok=True)
    sensitivity_dir.mkdir(parents=True, exist_ok=True)
    verify_ablation(destination)

    seeds = (68101,) if args.smoke else SEEDS
    files = []
    for problem in PROBLEMS:
        for seed in seeds:
            output = main_dir / f"{problem}_{seed}.csv"
            execute(problem, seed, output)
            files.append(output)
    for problem in ("branin", "hartmann6"):
        for seed in seeds:
            for margin in ("0.25", "1.00"):
                output = sensitivity_dir / f"{problem}_{seed}_margin{margin}.csv"
                execute(problem, seed, output, "--margin-only", "--margin", margin)
                files.append(output)

    if args.smoke:
        print(f"PASS: smoke run completed {len(files)} study jobs.")
        return

    archive_path = destination / "reproduced_raw_results.zip"
    temporary_archive = archive_path.with_suffix(".zip.tmp")
    with ZipFile(temporary_archive, "w", compression=ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(destination).as_posix())
    temporary_archive.replace(archive_path)
    print(f"PASS: packaged {len(files)} CSV files in {archive_path}.")


if __name__ == "__main__":
    main()
