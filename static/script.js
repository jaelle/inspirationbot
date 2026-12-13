'use strict';
document.querySelector('#generation-form').addEventListener('submit', function () {
  document.querySelector('#generate').disabled = true;
  document.querySelector('#generation-status').textContent = 'Generating suggestions… The first request can take longer while the model loads.';
});
// A restored back/forward page must not retain a disabled submit button.
window.addEventListener('pageshow', function () {
  document.querySelector('#generate').disabled = false;
  document.querySelector('#generation-status').textContent = '';
});
document.querySelectorAll('[data-copy]').forEach(function (button) {
  button.addEventListener('click', async function () {
    const field = document.getElementById(button.dataset.copy);
    const status = document.getElementById('copy-status');
    try {
      if (navigator.clipboard && window.isSecureContext) await navigator.clipboard.writeText(field.value);
      else {
        field.focus(); field.select();
        if (!document.execCommand('copy')) throw new Error('Clipboard unavailable');
      }
      status.textContent = 'Suggestion copied.';
    } catch (_) {
      field.focus(); field.select();
      status.textContent = 'Text selected. Use your device’s Copy command.';
    }
  });
});
