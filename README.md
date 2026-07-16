# Heart Disease Risk Estimator

A random forest that predicts heart disease risk and explains every prediction, deployable to GitHub Pages as a static site. The model runs entirely in the browser — no backend, and no user health data ever leaves the page.

**Educational demo. Not medical advice, and not a medical device.**

---

## Quick start

```bash
pip install -r requirements.txt
python train_model.py          # trains both models, writes docs/model.json
node tests/verify_js.js        # confirms the browser matches scikit-learn

cd docs && python -m http.server 8000   # open http://localhost:8000
```

A local server is required — browsers block `fetch()` on `file://` URLs, so opening `index.html` directly won't load the model.

## Deploying to GitHub Pages

1. Push this repo to GitHub.
2. **Settings → Pages → Source:** deploy from branch.
3. Pick your branch and set the folder to **`/docs`**.
4. Save. The site goes live at `https://<username>.github.io/<repo>/`.

Everything the site needs is committed in `docs/`, including `model.json`, so there's no build step.

---

## Read this first: the original dataset was unusable

This repo shipped with `data/heart_attack_prediction_dataset.csv` (8,763 rows, a synthetic Kaggle set). **It has no predictive signal** — its labels appear to be randomly assigned:

| Check | Result |
|---|---|
| Random forest, 5-fold CV AUC | **0.498** — worse than a coin flip |
| Strongest feature correlation with target | **0.019** — indistinguishable from zero |
| Heart attack rate, smokers vs non-smokers | **35.8% vs 36.4%** — smoking looks protective |

That last row is the giveaway. No amount of tuning fixes it; there is nothing in the data to learn. A model trained on it would output essentially random numbers, and an explainability layer would then invent confident medical-sounding reasons for those random numbers — worse than no tool at all, because it would be convincing.

So the model here is trained on the **UCI Cleveland Heart Disease** dataset (297 rows, real patients), which has genuine signal (CV AUC **0.857–0.910**). The original CSV is kept only as a reference for this comparison.

**Takeaway:** always check that a dataset has signal before building on it. A baseline AUC near 0.5 means stop.

---

## The two models

The full UCI feature set needs a fluoroscopy and a nuclear stress test — things a member of the public cannot self-report. So the project trains two models, and the site lets you pick:

| Mode | Features | CV AUC | Who can use it |
|---|---|---|---|
| **Basic** | 7 | **0.857** ± 0.069 | Anyone — no medical tests needed |
| **Clinical** | 13 | **0.910** ± 0.056 | Needs a stress test / fluoroscopy report |

Dropping the six clinical features costs only ~0.05 AUC while making the tool usable without a hospital visit. That trade is the whole reason Basic mode exists and is the default.

Both are `RandomForestClassifier(n_estimators=200, min_samples_leaf=5)`. The leaf-size floor matters on 297 rows; without it the trees memorize.

Metrics come from 10-fold cross-validation (the honest number at this sample size) plus a held-out 20% test split. The shipped model is refit on all 297 rows.

---

## How the explanation works

Each prediction is decomposed with the **decision-path (treeinterpreter) method**:

```
prediction = baseline + Σ (per-feature contributions)
```

Each tree routes your inputs through a series of splits. At every split the predicted probability shifts, and that shift is credited to the feature being tested. Averaging across all 200 trees gives each feature's contribution.

This is **exact, not approximate** — the decomposition reconstructs the model's output to floating-point precision. The UI shows the arithmetic reconciling, and `tests/verify_js.js` asserts the residual is under `1e-9` (it lands around `1e-15`).

---

## Two bugs worth knowing about

Both were caught by `tests/verify_js.js`, which replays all 297 rows through the JS and compares against scikit-learn. Both would have silently produced wrong predictions in the browser.

**1. Rounded thresholds flip branches.** Rounding tree thresholds to 4 decimals to shrink the JSON changed predictions by up to `0.004`. A patient sitting exactly on a split gets routed down the wrong branch to a different leaf. Thresholds are now exported at full float precision.

**2. scikit-learn compares in float32.** sklearn casts input data to `float32` internally but exports thresholds as `float64`. For `oldpeak = 0.6` against threshold `0.6000000014901161`, float32 `0.6` (`0.60000002…`) goes right while float64 `0.6` (`0.59999999…`) goes left — different leaf, different answer. `docs/model.js` calls `Math.fround()` on inputs to reproduce the cast exactly.

With both fixed, JS matches sklearn to **4.4e-16** across all 594 predictions (297 rows × 2 models).

If you port a scikit-learn tree model to another language, you will hit both of these.

---

## Layout

```
train_model.py        Trains both models, exports docs/model.json + test fixtures
requirements.txt
data/
  heart_disease_uci.csv                 Real UCI Cleveland data (used)
  heart_attack_prediction_dataset.csv   Original synthetic set (no signal, kept for reference)
docs/                 ← GitHub Pages serves this
  index.html
  style.css
  model.js            Random forest inference + explanation, plain JS
  app.js              Form handling and rendering
  model.json          Exported trees (486 KB)
tests/
  verify_js.js        Asserts JS == scikit-learn
  fixtures.json       Generated by train_model.py
```

`docs/model.js` runs in both the browser and Node, so the test harness exercises the exact code the site ships.

---

## Limitations — please read before trusting a number

- **297 patients.** Tiny. Accuracy could move several points on different data.
- **Collected in 1988.** Diagnosis and treatment have changed considerably.
- **Selection bias.** Every patient had already been referred for heart testing. The 46% baseline rate is far above the general population, so predictions are systematically too high for a typical person.
- **One hospital, one region.** Cleveland, Ohio — limited demographic diversity.
- **Predicts a 1988 angiographic diagnosis** of arterial narrowing — *not* whether someone will have a heart attack.
- **Sensitivity is ~71%.** It misses roughly 3 in 10 people who actually have heart disease. **A low score is not an all-clear.**
- **Sex is binary** because the 1988 dataset recorded only two values.

The "no chest pain raises risk" result is the clearest illustration of why the explainability layer matters. It isn't medical truth — it's selection bias, learned from *who ended up in the dataset*. The prediction alone would hide that. The breakdown makes it visible.

## License / attribution

Data: [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) (Detrano et al.), CC BY 4.0.
