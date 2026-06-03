# How To Use NTN Test Lab

## 1. Open the app

From source:

```bash
cd /Users/petertzimoulis/Documents/ntn-test-lab
python3 native_app.py
```

Packaged app on macOS:

- Open `dist/Neutrino Test Lab.app`

## 2. Add a dataset

In the `Dataset Library` tab:

- Click `Import folder` if your raw dataset is already in one folder.
- Click `Import files` if you want to choose individual files.
- Give the dataset a name when prompted.

The dataset will appear in the list and can be reused later.

## 3. Run the analysis

- Choose the dataset from the dropdown at the top of the app.
- Click `Run analysis`.
- Wait for the run to finish.

The app saves processed outputs and summary tables locally for that dataset.

## 4. View the results

Open the `Results` tab to:

- browse the main result catalog
- search rows
- inspect prediction tables
- preview confusion matrices
- open the saved matrix image directly

## 5. Check for updates

Open the `Updates` tab to:

- check whether a newer beta build exists on GitHub
- download the latest build
- install and relaunch from inside the app when supported

## 6. Where things are stored

- Imported datasets: `.neutrino_lab_state/datasets/`
- App settings: `.neutrino_lab_state/settings.json`
- Downloaded updates: `.neutrino_lab_state/updates/`
- Built-in sample data: `data/`
- Analysis outputs: `outputs/`

## Quick Tips

- Use `Refresh` if you added files outside the app.
- Use `Open raw folder` or `Open outputs folder` from `Dataset Library` to inspect files directly.
- If the packaged app is missing, rebuild it with:

```bash
cd /Users/petertzimoulis/Documents/ntn-test-lab
python3 build_app.py
```
