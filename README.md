# Neutrino Vote Analysis

This project analyzes whether crowdsourced Zooniverse classifications can approximate known simulated neutrino event labels using vote-only methods. The goal is to compare aggregation strategies such as majority vote, track-ratio thresholds, confidence weighting, user-reliability weighting, agreement filtering, timing/spam filtering, and simple ensembles without using physics or DNN metadata as predictive inputs.

## Project purpose

The central question is:

How well can user votes predict the correct event type, and which aggregation method performs best?

The project is designed as a small research toolkit rather than a one-off script. It:

- parses raw Zooniverse classifications from `annotations`
- normalizes answers and confidence values
- aggregates votes by subject
- evaluates multiple vote-only classifiers against truth labels
- saves summary tables, confusion matrices, and figures

## Data inputs

Place the 2.0 input files in [data/raw](/Users/petertzimoulis/Documents/The Peter Tests/data/raw).
Place the 3.0 input files in [data/datasets/3.0/raw](/Users/petertzimoulis/Documents/The Peter Tests/data/datasets/3.0/raw).

Supported files:

- `name-that-neutrino-classifications-4.csv`
  Raw Zooniverse classifications. The pipeline extracts:
  `subject_id`, `user_identifier`, `T0` answer, `T1` confidence, optional comments, and timing metadata such as `started_at`, `selected_at`, and `finished_at`.
- `name-that-neutrino-subjects (1).csv`
  Subject export used to crosswalk subject IDs to subject metadata such as `Run`, `Event`, and `Filename`.
- `name-that-neutrino-workflows (1).csv`
  Workflow export used to help identify the relevant workflow when a raw classification export contains multiple workflows.
- `combined_sim_DNN_data (1).csv`
  Simulation/truth table. In the currently linked dataset this file uses `ntn_category`, which the loader maps to binary truth labels for evaluation.
- `name-that-neutrino-subjects_2026_classified.xlsx`
  Optional prepared subject-level spreadsheet from the older confusion-matrix workflow. It is not used as a predictor. It is mainly helpful as a reference dataset or sanity-check source.

## Important label mapping

For prepared truth tables:

- `Interaction Type = 1` means `Track`
- `Interaction Type = 2` means `Cascade`

For the linked `combined_sim_DNN_data` file, the loader currently interprets:

- `ntn_category = 1` as `Cascade`
- `ntn_category = 2, 3, 4` as `Track`
- `ntn_category = 0` as `Skimming-like / excluded from binary truth`

That means the current raw CSV run evaluates only the subset of subjects that can be matched to a binary Track/Cascade truth label.

## Predictor guardrails

Allowed predictors are derived only from user behavior and user votes:

- user answer from `annotations`
- confidence from `annotations`
- subject ID
- user ID, username, or IP-derived repeat-user identifiers
- vote counts and vote ratios
- confidence-weighted vote totals
- user reliability scores estimated from vote outcomes
- timing-derived quality filters such as very fast, very slow, or spam-like voting patterns

Not allowed as predictive features:

- DNN prediction columns
- `DeepCoreQTotal`
- run/event values as predictors
- simulation truth columns as model inputs

Run/event and related subject metadata may still be used as join keys to attach truth labels. They are not used as predictors in the voting methods.

## Methods included

The main pipeline evaluates:

- `Individual Vote Matrix`
  Counts every counted user vote against the true subject label.
- `Walk Like a Duck / Majority Vote`
  Subject-level majority vote. Ties are skipped.
- `Track Ratio Threshold`
  Predicts Track when `track_votes / (track_votes + cascade_votes)` clears a threshold.
- `Confidence-Weighted Vote`
  Weights each vote by the user’s self-reported confidence.
- `High-Confidence Majority Vote`
  Re-runs subject voting using only higher-confidence votes.
- `High-Confidence Track Ratio`
  Threshold tests after restricting to higher-confidence votes.
- `Confident Duck`
  Only classifies subjects whose vote margin exceeds a chosen agreement threshold.
- `User Reliability Weighting (Global)`
  Exploratory same-dataset reliability weighting using truth labels from the same dataset.
- `User Reliability Weighting (LOO)`
  Leave-one-subject-out reliability weighting to reduce leakage.
- `Behavior-Filtered Majority / Track Ratio / Confidence-Weighted`
  Drops votes that look suspiciously fast, suspiciously slow, or spam-like before aggregation.
- `Ensemble Average`
  Averages several vote-only scores into a single Track score before thresholding.

## Track/Cascade mapping schemes

The code supports two binary mappings for user answers:

- `strict`
  Track = Through-Going / Starting / Stopping Track
  Cascade = Cascade
  Skimming is ignored
- `broad`
  Track = Through-Going / Starting / Stopping Track / Skimming
  Cascade = Cascade

This is useful because users may use `Skimming` in ways that behave more like Track votes.

## Timing and spam filters

The pipeline also computes per-classification timing from the raw Zooniverse metadata and can exclude likely low-quality votes. The current behavior filter marks votes when they are:

- extremely fast in absolute time
- extremely slow in absolute time
- strong per-user duration outliers
- from users whose pattern looks like rapid, repetitive answer spam

These filters are saved in the processed vote table so you can inspect or tune them later.

## Project structure

```text
neutrino_vote_analysis/
├── data/
│   ├── raw/
│   ├── processed/
│   └── outputs/
├── src/
│   ├── __init__.py
│   ├── load_data.py
│   ├── parse_annotations.py
│   ├── aggregate_votes.py
│   ├── voting_methods.py
│   ├── metrics.py
│   ├── plots.py
│   └── run_analysis.py
├── notebooks/
│   └── exploratory_analysis.ipynb
├── outputs/
│   ├── confusion_matrices/
│   ├── summary_tables/
│   └── figures/
├── README.md
└── requirements.txt
```

## Running the analysis

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the analysis:

```bash
python3 -m src.run_analysis
```

Choose a named dataset workspace:

```bash
python3 -m src.run_analysis --dataset 2.0
python3 -m src.run_analysis --dataset 3.0
```

Run against a custom raw-data folder:

```bash
python3 -m src.run_analysis --raw-dir /path/to/raw_export_folder --dataset-name "4.0 pilot"
```

Run the interactive app:

```bash
streamlit run app.py
```

Build a local desktop app for your current platform:

```bash
python3 build_app.py
```

That creates:

```text
macOS   -> dist/Neutrino Test Lab.app
Windows -> dist/Neutrino Test Lab/
Linux   -> dist/Neutrino Test Lab/
```

The desktop build launches as a native app window and packages the current `data/`, `outputs/`, and `src/` folders alongside the app runtime.

Platform notes:

- macOS builds use the Cocoa webview backend.
- Windows builds use the WinForms webview backend. Test machines should have Microsoft Edge WebView2 Runtime available.
- Linux builds use the Qt backend through `pywebview[qt]`.

## GitHub beta hosting

This app is set up to work well with a GitHub-based beta flow:

- keep the source on GitHub
- let GitHub Actions build macOS, Windows, and Linux artifacts on pushes to `main`
- publish a rolling prerelease tagged `beta-latest`
- point testers to the in-app Beta Updates panel in `Settings & Exports`
- let packaged desktop builds compare their installed version with the latest GitHub beta, download the right asset for the current OS, and install/relaunch from inside the app

The workflow file lives at [.github/workflows/beta-release.yml](/Users/petertzimoulis/Documents/The Peter Tests/.github/workflows/beta-release.yml).

Important note for a truly closed beta:

- a public GitHub repo makes the in-app release check simple
- a private GitHub repo can still host builds for collaborators, but the app cannot anonymously poll private releases without extra auth or a separate download host

Generated confusion-matrix PNG caches are intentionally not tracked in GitHub. The app can still render matrices from the summary metrics when a saved PNG is missing.

Repository note:

- this GitHub repo is intentionally app-first and lightweight
- raw datasets, processed CSVs, exported tables, and generated figures stay local and are not committed
- use the app's dataset library or your local `data/` folders for working files

The app can switch between dataset workspaces, run analysis for the selected dataset, upload a new custom raw-data bundle, and then read the generated CSV outputs. It gives you:

- a test explorer with dropdowns and sliders for method family, mapping, threshold, classification depth, and Gold Medal user-z variants
- matching metrics, saved confusion matrices, and subject-level prediction tables
- a Gold Medal lab with editable user-score tables plus time and accuracy distribution plots
- a general table lab for inspecting or temporarily editing loaded CSV slices in-session

Optional overrides:

```bash
python3 -m src.run_analysis --workflow-id 21952
python3 -m src.run_analysis --workflow-id 21952 --subject-set-id 106373
```

The current linked raw classifications export contains multiple workflows. By default the loader tries to choose the most relevant workflow automatically, but using `--workflow-id` is the safest option when you know which workflow you want.

## Outputs

For the 2.0 workspace, generated tables are written locally to [outputs/summary_tables](/Users/petertzimoulis/Documents/The Peter Tests/outputs/summary_tables).

Processed intermediate tables are written locally to [data/processed](/Users/petertzimoulis/Documents/The Peter Tests/data/processed).

Figures are written locally to [outputs/figures](/Users/petertzimoulis/Documents/The Peter Tests/outputs/figures). Confusion matrix PNGs are generated locally under [outputs/confusion_matrices](/Users/petertzimoulis/Documents/The Peter Tests/outputs/confusion_matrices) when analysis is run.

Other datasets write to their own local workspaces under [outputs/datasets](/Users/petertzimoulis/Documents/The Peter Tests/outputs/datasets) and [data/processed](/Users/petertzimoulis/Documents/The Peter Tests/data/processed).

## Interpreting results

Keep these comparisons separate:

- full-dataset methods
- quality-filtered full-dataset methods
- high-confidence subset methods

A method that skips many subjects can still be useful, but it is not directly comparable to a method that classifies every subject.

Also keep in mind:

- majority vote may not be the best baseline
- lower Track Ratio thresholds can recover more Tracks
- confidence weighting may help if high-confidence users are meaningfully better
- broad Skimming-as-Track mapping may outperform strict mapping in some datasets
- user-reliability weighting is informative, but global same-dataset weighting is exploratory and can overfit

## Limitations

- The currently linked raw/truth files do not produce a full truth label for every subject; only the matched subset is evaluated.
- The raw classifications export mixes several workflows, so workflow selection matters.
- The dataset may include repeated users and anonymous users identified only by IP-style handles.
- User labels are multiclass while the main evaluation target is binary.
- Confidence is self-reported.
- Timing filters are heuristic and should be stress-tested.
- Reliability weighting can overfit if not cross-validated.
- DNN or physics metadata should not be used as predictors if the goal is a vote-only benchmark.
