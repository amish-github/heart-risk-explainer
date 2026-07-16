/**
 * Random forest inference + explanation, in plain JavaScript.
 *
 * The trees are exported from scikit-learn by train_model.py. Running them here
 * means the whole app is a static site: no backend, and no user's health data
 * ever leaves the browser.
 */

const HeartModel = (() => {

  let bundle = null;

  async function load(url = 'model.json') {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Could not load model (HTTP ${res.status})`);
    bundle = await res.json();
    return bundle;
  }

  const get = (mode) => {
    if (!bundle) throw new Error('Model not loaded yet');
    return bundle[mode];
  };

  /**
   * Build the feature vector in the order the model expects.
   *
   * Math.fround is essential, not cosmetic. scikit-learn casts input data to
   * float32 before walking its trees, while exporting thresholds as float64. On
   * a value sitting exactly at a split, the two precisions disagree and the
   * sample takes a different branch. Real example from this model: oldpeak=0.6
   * against threshold 0.6000000014901161 — float32(0.6) is 0.6000000238, which
   * goes right, but float64 0.6 is 0.5999999999, which goes left. That lands on
   * a different leaf and silently shifts the prediction.
   *
   * Math.fround reproduces the float32 cast exactly, so the browser matches
   * sklearn bit-for-bit. tests/verify_js.js locks this in.
   */
  const vectorize = (m, values) => m.features.map((f) => Math.fround(values[f]));

  /**
   * Walk one tree, collecting the probability at every node along the path.
   * sklearn's convention: go left when value <= threshold. Leaves use -1 children.
   */
  function walk(tree, x) {
    const path = [];
    let node = 0;
    while (tree.l[node] !== -1) {
      const feat = tree.f[node];
      path.push({ node, feat });
      node = x[feat] <= tree.t[node] ? tree.l[node] : tree.r[node];
    }
    path.push({ node, feat: -1 });
    return path;
  }

  /**
   * Predict, and attribute the result to individual features.
   *
   * Each split moves the predicted probability from its parent node's value to
   * the child's; that delta is credited to the feature the split tested. Summing
   * deltas across all trees decomposes the forest's output exactly:
   *
   *     prediction = baseline + Σ contributions
   *
   * (This is the treeinterpreter decomposition — exact for tree ensembles,
   * unlike a post-hoc approximation.)
   */
  function explain(mode, values) {
    const m = get(mode);
    const x = vectorize(m, values);
    const n = m.trees.length;

    const contrib = new Array(m.features.length).fill(0);
    let baseline = 0;
    let prediction = 0;

    for (const tree of m.trees) {
      const path = walk(tree, x);
      baseline += tree.v[path[0].node];           // root = tree's prior
      prediction += tree.v[path[path.length - 1].node];  // leaf = tree's answer

      for (let i = 0; i < path.length - 1; i++) {
        const delta = tree.v[path[i + 1].node] - tree.v[path[i].node];
        contrib[path[i].feat] += delta;
      }
    }

    baseline /= n;
    prediction /= n;
    for (let i = 0; i < contrib.length; i++) contrib[i] /= n;

    const contributions = m.features
      .map((f, i) => ({ feature: f, value: values[f], contribution: contrib[i] }))
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

    // Should be ~1e-15. Surfaced in the UI as an arithmetic check.
    const sum = contrib.reduce((a, b) => a + b, 0);
    const residual = Math.abs(prediction - (baseline + sum));

    return { prediction, baseline, contributions, residual, metrics: m.metrics };
  }

  /** Plain predict_proba, used by the test harness to compare against sklearn. */
  function predict(mode, values) {
    const m = get(mode);
    const x = vectorize(m, values);
    let total = 0;
    for (const tree of m.trees) {
      const path = walk(tree, x);
      total += tree.v[path[path.length - 1].node];
    }
    return total / m.trees.length;
  }

  const dataset = () => get('basic') && bundle.dataset;

  return { load, explain, predict, dataset, get };
})();

// Make available to Node for the verification harness, and to the page in browsers.
if (typeof module !== 'undefined' && module.exports) module.exports = HeartModel;
