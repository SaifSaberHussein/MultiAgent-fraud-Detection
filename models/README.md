# MLP model experiments

Folder names describe the experiment stage. Historical notebook outputs retain the names printed when the experiments ran. Reports/Fraud_MLP_Experiment_Report_updated.pdf uses the current folder names. The original PDF retains the old names because it was open and locked during the update.

| Previous folder | Current folder | Contents |
| --- | --- | --- |
| `20261113_181057` | `01_mlp_128_baseline_50_iterations` | 128-neuron baseline, 50 iterations; threshold 0.35 and comparison CSVs. |
| `tuning_20261113_181347` | `02_mlp_tuning_incomplete` | Incomplete earlier tuning attempt; saved models report 6 and 0 iterations. Not selected for evaluation. |
| `tuning_20261113_182308` | `03_mlp_tuning_screening_20_iterations` | Four 20-iteration learning-rate/alpha screening models and validation comparison. |
| `final_comparison_20261113_203935` | `04_mlp_128_tuned_50_iterations` | 128-neuron tuned candidate, 50 iterations, learning rate 0.0005 and alpha 0.001; baseline comparison. |
| `selected_20261113_204248` | `05_mlp_final_model_and_test_results` | Selected model bundle with threshold 0.30, validation threshold table and test_results subfolder. |

New notebook exports use descriptive prefixes plus timestamps to preserve separate runs.
