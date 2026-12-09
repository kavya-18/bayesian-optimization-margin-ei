# Decreasing-Margin Expected Improvement

I tested whether asking for larger improvements early in Bayesian optimization helps find better solutions under a fixed evaluation budget. I modified Expected Improvement (EI) by introducing a margin that decreases linearly from 0.50 to zero on the standardized output scale.

This IENG 681 project at West Virginia University compared the proposed method with random search, Probability of Improvement, standard EI, and Lower Confidence Bound. The main study used five synthetic benchmarks and 20 paired replications per benchmark, for 500 method runs. Within each replication, all methods shared the same starting points.

![Convergence across the five benchmark functions](figures/convergence.png)

## Results

The decreasing margin did not consistently improve final simple regret. It finished behind the strongest observed baseline on Branin and both Hartmann benchmarks after adjustment for multiple comparisons. It had the lowest observed median on Rastrigin, while the paired comparison against LCB was inconclusive.

The [report](IENG681_Final_Report_Kavya_Parige_Expanded.pdf) includes the full results, sensitivity analysis, and proofs about how the margin changes acquisition scores on the same fitted model.

## Reproduce the results

Start with [the reproduction instructions](REPRODUCING.md). The included archive contains the raw synthetic benchmark results, and the analysis script regenerates the plots and numerical tables.

ChatGPT assisted with the implementation, analysis, figures, and drafting. I ran the original experiments and used the saved evaluations for the reported results.
