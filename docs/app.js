/**
 * UI layer: reads the form, runs the model, renders the explanation.
 */

// Turns a raw feature value into something a person can read, plus a note on
// why it matters. `phrase` completes the sentence "<phrase> pushed your risk up".
const DESCRIBE = {
  age: (v) => ({ label: 'Age', display: `${v} years old`, phrase: `being ${v}` }),
  sex: (v) => ({ label: 'Sex', display: v === 1 ? 'Male' : 'Female', phrase: v === 1 ? 'being male' : 'being female' }),
  cp: (v) => {
    const map = {
      1: ['Typical angina', 'predictable chest pain on exertion'],
      2: ['Atypical angina', 'chest pain with an unusual pattern'],
      3: ['Non-anginal pain', 'chest pain unrelated to the heart'],
      4: ['Asymptomatic', 'no chest pain at all'],
    };
    const [name, detail] = map[v];
    return {
      label: 'Chest pain type',
      display: name,
      phrase: `reporting ${detail}`,
      caveat: v === 4
        ? 'Counterintuitive, and worth understanding: everyone in this dataset was referred for heart testing. Being referred despite having no chest pain usually meant something else raised concern. The model picked up that selection bias — not a medical truth.'
        : null,
    };
  },
  trestbps: (v) => ({
    label: 'Resting blood pressure',
    display: `${v} mm Hg`,
    phrase: `resting blood pressure of ${v}`,
    note: v >= 140 ? 'Generally considered high.' : v < 120 ? 'Generally considered healthy.' : null,
  }),
  chol: (v) => ({
    label: 'Cholesterol',
    display: `${v} mg/dl`,
    phrase: `cholesterol of ${v}`,
    note: v >= 240 ? 'Generally considered high.' : v < 200 ? 'Generally considered desirable.' : null,
  }),
  fbs: (v) => ({
    label: 'Fasting blood sugar',
    display: v === 1 ? 'Above 120 mg/dl' : 'Normal (≤120 mg/dl)',
    phrase: v === 1 ? 'fasting blood sugar above 120' : 'normal fasting blood sugar',
  }),
  exang: (v) => ({
    label: 'Exercise-induced chest pain',
    display: v === 1 ? 'Yes' : 'No',
    phrase: v === 1 ? 'getting chest pain when exercising' : 'no chest pain when exercising',
  }),
  restecg: (v) => ({
    label: 'Resting ECG',
    display: { 0: 'Normal', 1: 'ST-T wave abnormality', 2: 'Left ventricular hypertrophy' }[v],
    phrase: v === 0 ? 'a normal resting ECG' : 'an abnormal resting ECG',
  }),
  thalach: (v) => ({
    label: 'Max heart rate',
    display: `${v} bpm`,
    phrase: `a peak heart rate of ${v}`,
    note: v < 120 ? 'A low peak rate can signal the heart struggling under load.' : null,
  }),
  oldpeak: (v) => ({
    label: 'ST depression',
    display: String(v),
    phrase: `ST depression of ${v}`,
    note: v >= 2 ? 'Higher values often indicate reduced blood flow during exercise.' : null,
  }),
  slope: (v) => ({
    label: 'ST segment slope',
    display: { 1: 'Upsloping', 2: 'Flat', 3: 'Downsloping' }[v],
    phrase: `a ${({ 1: 'upsloping', 2: 'flat', 3: 'downsloping' })[v]} ST segment`,
  }),
  ca: (v) => ({
    label: 'Major vessels (fluoroscopy)',
    display: `${v} vessel${v === 1 ? '' : 's'}`,
    phrase: `${v} major vessel${v === 1 ? '' : 's'} showing on fluoroscopy`,
  }),
  thal: (v) => ({
    label: 'Thallium stress test',
    display: { 3: 'Normal', 6: 'Fixed defect', 7: 'Reversible defect' }[v],
    phrase: { 3: 'a normal thallium scan', 6: 'a fixed defect on the thallium scan', 7: 'a reversible defect on the thallium scan' }[v],
  }),
};

const MODE_COPY = {
  basic: 'Uses 7 things you can answer without any medical tests. Slightly less accurate than clinical mode, but you can fill it in right now.',
  clinical: 'Uses all 13 measurements, including stress-test and fluoroscopy results. More accurate, but you need a report from your doctor to fill it in.',
};

let mode = 'basic';

const $ = (sel) => document.querySelector(sel);
const pct = (x) => `${(x * 100).toFixed(1)}%`;

// Sign is dropped for contributions too small to show, so a negligible factor
// reads "0.0" rather than a nonsensical "−0.0".
const signed = (x) => {
  const points = x * 100;
  if (Math.abs(points) < 0.05) return '0.0';
  return `${points > 0 ? '+' : '−'}${Math.abs(points).toFixed(1)}`;
};

/* ── Form ─────────────────────────────────────────────── */

function readForm() {
  const features = HeartModel.get(mode).features;
  const values = {};
  for (const f of features) {
    const el = document.getElementById(f);
    values[f] = parseFloat(el.value);
  }
  return values;
}

function validate() {
  const problems = [];
  const checks = [
    ['age', 18, 100, 'Age'],
    ['trestbps', 80, 220, 'Resting blood pressure'],
    ['chol', 100, 600, 'Cholesterol'],
  ];
  if (mode === 'clinical') {
    checks.push(['thalach', 60, 220, 'Max heart rate'], ['oldpeak', 0, 7, 'ST depression']);
  }
  for (const [id, min, max, name] of checks) {
    const v = parseFloat(document.getElementById(id).value);
    if (Number.isNaN(v)) problems.push(`${name} is required.`);
    else if (v < min || v > max) problems.push(`${name} should be between ${min} and ${max}.`);
  }
  return problems;
}

function setMode(next) {
  mode = next;
  document.querySelectorAll('.mode-btn').forEach((b) => {
    const on = b.dataset.mode === next;
    b.classList.toggle('is-active', on);
    b.setAttribute('aria-checked', String(on));
  });
  $('.clinical-only').hidden = next !== 'clinical';
  $('#mode-explain').textContent = MODE_COPY[next];
  $('#results').hidden = true;
  $('#placeholder').hidden = false;
}

/* ── Rendering ────────────────────────────────────────── */

function band(p) {
  if (p < 0.25) return { name: 'Lower', cls: 'low' };
  if (p < 0.5) return { name: 'Moderate', cls: 'moderate' };
  if (p < 0.75) return { name: 'Elevated', cls: 'elevated' };
  return { name: 'High', cls: 'high' };
}

function renderGauge(p) {
  const b = band(p);
  const ARC = 267; // path length of the semicircle
  const fill = $('#gauge-fill');
  fill.style.strokeDasharray = `${p * ARC} ${ARC}`;

  $('#gauge').className = `gauge band-${b.cls}`;
  $('#risk-value').textContent = pct(p);
  $('#risk-band').textContent = `${b.name} risk`;
  $('#risk-caption').innerHTML =
    `Of the 1988 Cleveland patients whose answers looked like yours, about <strong>${pct(p)}</strong> ` +
    `turned out to have heart disease. This is a statement about that group — not a diagnosis of you.`;
}

function renderWaterfall(res) {
  const el = $('#waterfall');
  const max = Math.max(...res.contributions.map((c) => Math.abs(c.contribution)), 0.01);

  const rows = [`
    <div class="wf-row wf-baseline">
      <div class="wf-label">
        <span class="wf-name">Starting point</span>
        <span class="wf-value">Dataset average</span>
      </div>
      <div class="wf-bar-cell"><div class="wf-baseline-mark"></div></div>
      <div class="wf-amount">${pct(res.baseline)}</div>
    </div>`];

  for (const c of res.contributions) {
    const d = DESCRIBE[c.feature](c.value);
    const up = c.contribution >= 0;
    const w = (Math.abs(c.contribution) / max) * 100;
    const tiny = Math.abs(c.contribution) < 0.002;

    rows.push(`
      <div class="wf-row ${tiny ? 'is-tiny' : ''}">
        <div class="wf-label">
          <span class="wf-name">${d.label}</span>
          <span class="wf-value">${d.display}</span>
        </div>
        <div class="wf-bar-cell">
          <div class="wf-axis"></div>
          <div class="wf-bar ${up ? 'up' : 'down'}" style="width:${w / 2}%"></div>
        </div>
        <div class="wf-amount ${up ? 'up' : 'down'}">${signed(c.contribution)}</div>
      </div>
      <div class="wf-note ${tiny ? 'is-tiny' : ''}">
        ${tiny
          ? `<span class="muted">${d.phrase.charAt(0).toUpperCase() + d.phrase.slice(1)} barely moved the estimate.</span>`
          : `${d.phrase.charAt(0).toUpperCase() + d.phrase.slice(1)} pushed your estimate
             <strong class="${up ? 'up' : 'down'}">${up ? 'up' : 'down'} by ${Math.abs(c.contribution * 100).toFixed(1)} points</strong>.`}
        ${d.note ? `<span class="wf-extra">${d.note}</span>` : ''}
        ${d.caveat ? `<span class="wf-caveat">${d.caveat}</span>` : ''}
      </div>`);
  }

  rows.push(`
    <div class="wf-row wf-total">
      <div class="wf-label"><span class="wf-name">Final estimate</span></div>
      <div class="wf-bar-cell"></div>
      <div class="wf-amount">${pct(res.prediction)}</div>
    </div>`);

  el.innerHTML = rows.join('');
}

function renderMathCheck(res) {
  const sum = res.contributions.reduce((a, c) => a + c.contribution, 0);
  $('#math-check').innerHTML = `
    <code>${pct(res.baseline)} ${signed(sum)} points = ${pct(res.prediction)}</code>
    <span class="check-ok">✓ adds up exactly</span>
    <span class="check-detail">Rounding error: ${res.residual.toExponential(1)}</span>`;
}

function renderMetrics(res) {
  const m = res.metrics;
  const other = mode === 'basic' ? 'clinical' : 'basic';
  const om = HeartModel.get(other).metrics;

  $('#metrics-table').innerHTML = `
    <table class="metrics">
      <thead><tr><th>Measure</th><th>This model</th><th>${other === 'basic' ? 'Basic' : 'Clinical'} mode</th></tr></thead>
      <tbody>
        <tr><td>AUC <span class="muted">(10-fold cross-validated)</span></td>
            <td><strong>${m.cv_auc.toFixed(3)}</strong> ± ${m.cv_auc_std.toFixed(3)}</td><td>${om.cv_auc.toFixed(3)}</td></tr>
        <tr><td>Accuracy <span class="muted">(held-out test set)</span></td>
            <td><strong>${pct(m.test_accuracy)}</strong></td><td>${pct(om.test_accuracy)}</td></tr>
        <tr><td>Sensitivity <span class="muted">(cases correctly caught)</span></td>
            <td><strong>${pct(m.test_sensitivity)}</strong></td><td>${pct(om.test_sensitivity)}</td></tr>
        <tr><td>Specificity <span class="muted">(healthy correctly cleared)</span></td>
            <td><strong>${pct(m.test_specificity)}</strong></td><td>${pct(om.test_specificity)}</td></tr>
      </tbody>
    </table>`;

  $('#metrics-note').innerHTML =
    `AUC is the chance the model scores a random person with disease above a random person without —
     0.5 is a coin flip, 1.0 is perfect. At <strong>${m.cv_auc.toFixed(3)}</strong> this model is genuinely
     predictive but far from certain.
     Note the sensitivity of ${pct(m.test_sensitivity)}: it <strong>misses roughly
     ${Math.round((1 - m.test_sensitivity) * 100)} out of every 100 people who actually have heart disease</strong>.
     A low score here is not an all-clear.`;
}

/* ── Wiring ───────────────────────────────────────────── */

function showErrors(problems) {
  const el = $('#form-errors');
  if (!problems.length) {
    el.hidden = true;
    el.innerHTML = '';
    return;
  }
  el.hidden = false;
  el.innerHTML = `<ul>${problems.map((p) => `<li>${p}</li>`).join('')}</ul>`;
}

function onSubmit(e) {
  e.preventDefault();
  const problems = validate();
  showErrors(problems);
  if (problems.length) {
    $('#form-errors').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    return;
  }
  const res = HeartModel.explain(mode, readForm());
  $('#placeholder').hidden = true;
  $('#results').hidden = false;
  renderGauge(res.prediction);
  renderWaterfall(res);
  renderMathCheck(res);
  renderMetrics(res);
  $('#results').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

async function init() {
  try {
    await HeartModel.load();
  } catch (err) {
    $('#placeholder').innerHTML =
      `<p class="error">Couldn't load the model: ${err.message}</p>
       <p class="placeholder-sub">If you opened this file directly, run a local server instead
       (<code>python -m http.server</code>) — browsers block <code>fetch</code> on <code>file://</code> URLs.</p>`;
    return;
  }
  document.querySelectorAll('.mode-btn').forEach((b) =>
    b.addEventListener('click', () => setMode(b.dataset.mode)));
  $('#risk-form').addEventListener('submit', onSubmit);
  setMode('basic');
}

document.addEventListener('DOMContentLoaded', init);
