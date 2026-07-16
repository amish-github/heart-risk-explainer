/**
 * Verifies the browser's JS inference reproduces scikit-learn exactly.
 *
 * train_model.py writes fixtures.json with predictions straight from sklearn.
 * This replays those same rows through docs/model.js and compares.
 *
 * Also checks the explanation is a true decomposition:
 *     baseline + Σ contributions == prediction
 *
 * Usage:  node tests/verify_js.js   (run train_model.py first)
 */

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const HeartModel = require(path.join(ROOT, 'docs', 'model.js'));

// model.js calls fetch(); in Node we hand it the file directly.
const bundle = JSON.parse(fs.readFileSync(path.join(ROOT, 'docs', 'model.json'), 'utf8'));
global.fetch = async () => ({ ok: true, status: 200, json: async () => bundle });

const TOL = 1e-9;

(async () => {
  await HeartModel.load();
  const fixtures = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures.json'), 'utf8'));

  let failures = 0;
  let maxPredDiff = 0;
  let maxResidual = 0;

  for (const [i, fx] of fixtures.entries()) {
    for (const mode of ['basic', 'clinical']) {
      const expected = fx[`${mode}_proba`];
      const actual = HeartModel.predict(mode, fx.inputs);
      const diff = Math.abs(actual - expected);
      maxPredDiff = Math.max(maxPredDiff, diff);

      if (diff > TOL) {
        console.error(`FAIL row ${i} [${mode}]: sklearn=${expected} js=${actual} diff=${diff}`);
        failures++;
      }

      // The explanation must reconstruct the prediction exactly.
      const ex = HeartModel.explain(mode, fx.inputs);
      const sum = ex.contributions.reduce((a, c) => a + c.contribution, 0);
      const residual = Math.abs(ex.prediction - (ex.baseline + sum));
      maxResidual = Math.max(maxResidual, residual);

      if (residual > 1e-9) {
        console.error(`FAIL row ${i} [${mode}]: explanation doesn't add up, residual=${residual}`);
        failures++;
      }
      if (Math.abs(ex.prediction - expected) > TOL) {
        console.error(`FAIL row ${i} [${mode}]: explain() disagrees with predict()`);
        failures++;
      }
    }
  }

  const n = fixtures.length;
  console.log(`Checked ${n} rows x 2 models = ${n * 2} predictions`);
  console.log(`  Max |JS - sklearn|              : ${maxPredDiff.toExponential(2)}`);
  console.log(`  Max |prediction - (base + Σc)|  : ${maxResidual.toExponential(2)}`);
  console.log(failures === 0
    ? '\nPASS — JS matches scikit-learn, and every explanation reconstructs its prediction.'
    : `\nFAIL — ${failures} problem(s).`);

  process.exit(failures === 0 ? 0 : 1);
})();
