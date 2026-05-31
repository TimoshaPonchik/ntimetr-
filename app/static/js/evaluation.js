(function () {
    const root = document.getElementById('eval-progress');
    if (!root || root.dataset.done === '1') return;
    const jobId = root.dataset.jobId;
    const statusEl = root.querySelector('.eval-status');
    const fillEl = root.querySelector('.llm-job__fill');

    async function tick() {
        try {
            const resp = await fetch(`/evaluation/jobs/${jobId}`);
            if (!resp.ok) return setTimeout(tick, 2000);
            const data = await resp.json();
            if (statusEl) statusEl.textContent = data.status || '';
            if (fillEl && typeof data.ratio === 'number') {
                fillEl.style.width = (Math.min(1, Math.max(0, data.ratio)) * 100).toFixed(0) + '%';
            }
            if (data.done) {
                // Перезагружаем страницу, чтобы серверный Jinja отрисовал результаты.
                window.location.reload();
                return;
            }
        } catch (_) { /* ignore network blip */ }
        setTimeout(tick, 2000);
    }
    tick();
})();
