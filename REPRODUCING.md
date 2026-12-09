# IENG 681 reproducibility archive

**Kavya Parige, West Virginia University**

This archive contains the original experiment scripts, the original raw results,
the saved experiment dependencies, the analysis script, and a launcher for the
full paired study. Run commands from the folder containing this README.

## Reproduce the reported figures and statistics from the original results

The original analysis used Python 3.12.16 with the package versions in
`requirements-analysis.txt`. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv-analysis
.\.venv-analysis\Scripts\python.exe -m pip install -r requirements-analysis.txt
.\.venv-analysis\Scripts\python.exe analyze.py ieng681_raw_results.zip analysis_output
```

On another system, call the Python executable from the equivalent environment.
The script audits 100 main CSVs and 80 diagnostic CSVs, containing 63,500 and
8,000 evaluation rows. It writes four plots in PDF and PNG form, along with:

| Output | Contents |
|---|---|
| main_metrics.csv | Final-regret mean, standard error and median, threshold attainment, conditional evaluations to threshold, and mean sequential time |
| paired_tests.csv | Paired signed-rank comparisons against all baselines, Holm adjustment across 20 tests, and the strongest-baseline flags |
| margin_sensitivity.csv | Results for margins 0, 0.25, 0.50 and 1.00 on Branin and Hartmann-6 |
| audit.txt | Data validation summary |

Threshold attainment means simple regret ≤ 1. The evaluation count is conditional on
reaching the threshold. The figure log floor is 1e-12. Convergence bands show one
standard error on either side of the mean log10 regret. The sampling figure uses
Branin seed 68101. Zero-margin standard EI is the ablation at margin 0.

## Rerun the optimization experiments from scratch

The original runs used Windows 11 Home (10.0.26300), Python 3.13.5, an
AMD Ryzen 7 5825U, about 15.4 GiB RAM, and one numerical-library thread.
The original package freeze is included as `requirements.txt`.

```powershell
py -3.13 -m venv .venv-study
.\.venv-study\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-study\Scripts\python.exe benchmarks.py
.\.venv-study\Scripts\python.exe branin_pilot.py
.\.venv-study\Scripts\python.exe run_experiments.py --problem ackley --seed 681 --output ackley_pilot.csv
.\.venv-study\Scripts\python.exe reproduce.py --output-dir replayed_runs
.\.venv-analysis\Scripts\python.exe analyze.py replayed_runs/reproduced_raw_results.zip replayed_analysis
```

The launcher first checks the zero-margin ablation at Branin seed 681. It then
runs the five main benchmarks on seeds 68101 through 68120. Each seed uses a
common initial design across random search, PI, EI, LCB and Margin EI. The same
seeds are used for additional 0.25 and 1.00 margins on Branin and Hartmann-6.
Existing complete CSVs in the output directory are reused. Choose a new output
directory for a fresh replay. Wall-clock times vary with hardware and system load.
Numerical versions and platform differences can affect candidate rankings.

For a quick launcher check, run:

```powershell
.\.venv-study\Scripts\python.exe reproduce.py --smoke --output-dir smoke_runs
```

The smoke option runs the ablation check and one seed per benchmark and diagnostic
margin. The analysis command requires a complete archive and a smoke run does
not produce one.

## Credits

Benchmark definitions follow the Simon Fraser University Virtual Library of
Simulation Experiments (Surjanovic and Bingham), with the unscaled BoTorch
Hartmann-6 convention. The report cites the benchmark and software sources.
ChatGPT assisted with implementation, analysis, and documentation. The author
executed the original optimization runs on her Windows computer.
