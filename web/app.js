const $ = (id) => document.getElementById(id);
const form = $('analyze-form');
const input = $('sentence');
const analyzeButton = $('analyze-button');
const resultPanel = document.querySelector('.results-panel');
const labels = { positive: 'Positive', neutral: 'Neutral', negative: 'Negative' };
let busy = false;
let ready = false;

function updateCount() {
  $('character-count').textContent = `${input.value.length.toLocaleString('en-US')} / 2,000`;
  analyzeButton.disabled = busy || !ready || !input.value.trim();
}

function resetResults() {
  $('empty-state').hidden = false;
  $('result-content').hidden = true;
  $('result-announcement').textContent = '';
  $('error-message').hidden = true;
  $('timing').textContent = 'Ready when you are';
}

function setBusy(value) {
  busy = value;
  resultPanel.setAttribute('aria-busy', String(value));
  input.disabled = value;
  $('clear-button').disabled = value;
  document.querySelectorAll('.example').forEach((button) => { button.disabled = value; });
  $('button-label').textContent = value ? 'Analyzing…' : 'Analyze sentiment';
  updateCount();
}

async function checkConnection() {
  try {
    const response = await fetch('/api/health', { signal: AbortSignal.timeout(10000) });
    if (!response.ok) throw new Error('App unavailable');
    const result = await response.json();
    if (result.status !== 'ready') throw new Error('Models unavailable');
    ready = true;
    $('connection-status').className = 'status ready';
    $('connection-text').textContent = 'Models ready · offline';
  } catch {
    ready = false;
    $('connection-status').className = 'status offline';
    $('connection-text').textContent = 'Disconnected';
    $('error-message').textContent = 'Cannot reach the local app. Keep its terminal open, then reload this page.';
    $('error-message').hidden = false;
  }
  updateCount();
}

function showResult(result) {
  for (const name of ['bert', 'baseline']) {
    const prediction = result.predictions[name];
    if (!Object.hasOwn(labels, prediction.label) || !Number.isFinite(prediction.confidence) || prediction.confidence < 0 || prediction.confidence > 1) {
      throw new Error('The model returned an invalid result. Please restart the app.');
    }
  }
  $('analyzed-sentence').textContent = result.sentence;
  for (const name of ['bert', 'baseline']) {
    const prediction = result.predictions[name];
    $(`${name}-card`).className = `model-card ${prediction.label}`;
    $(`${name}-label`).textContent = labels[prediction.label];
    $(`${name}-confidence`).textContent = `${(prediction.confidence * 100).toFixed(1)}%`;
    $(`${name}-meter`).value = prediction.confidence;
  }
  $('agreement-symbol').textContent = result.agreement ? '=' : '≠';
  $('agreement-title').textContent = result.agreement ? 'Both models agree on the sentiment' : 'The models read this differently';
  $('agreement-detail').textContent = result.agreement ? 'Agreement is a useful comparison, but both models can still be wrong.' : 'Different learned patterns can lead to different labels. Review the sentence in context.';
  $('timing').textContent = `${Math.round(result.elapsed_ms).toLocaleString('en-US')} ms · local inference`;
  $('empty-state').hidden = true;
  $('result-content').hidden = false;
  $('result-announcement').textContent = `BERT: ${labels[result.predictions.bert.label]}, ${(result.predictions.bert.confidence * 100).toFixed(1)} percent confidence. Baseline: ${labels[result.predictions.baseline.label]}, ${(result.predictions.baseline.confidence * 100).toFixed(1)} percent confidence.`;
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (busy || !ready || !input.value.trim()) return;
  resetResults();
  setBusy(true);
  $('timing').textContent = 'Reading your sentence…';
  try {
    const response = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sentence: input.value }),
      signal: AbortSignal.timeout(60000),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Analysis failed. Please try again.');
    showResult(result);
  } catch (error) {
    $('timing').textContent = 'Analysis interrupted';
    $('error-message').textContent = error.name === 'TimeoutError' ? 'Analysis took too long. Please try a shorter sentence.' : error instanceof TypeError ? 'Connection lost. Keep the app terminal open, then reload the page.' : error.message;
    $('error-message').hidden = false;
  } finally {
    setBusy(false);
  }
});

input.addEventListener('input', () => { resetResults(); updateCount(); });
input.addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
    event.preventDefault();
    form.requestSubmit();
  }
});
$('clear-button').addEventListener('click', () => { input.value = ''; resetResults(); updateCount(); input.focus(); });
document.querySelectorAll('.example').forEach((button) => {
  button.addEventListener('click', () => {
    input.value = button.dataset.example;
    resetResults();
    updateCount();
    input.focus();
  });
});
checkConnection();
