// Лёгкий поллер прогресса фоновых LLM-задач (pull / create).
// Стартует только если на странице есть незавершённые задачи,
// останавливается, когда все они закончились.
(function () {
    const items = document.querySelectorAll('.llm-job[data-done="0"]');
    if (items.length === 0) return;

    const pending = new Set();
    items.forEach((el) => pending.add(el.dataset.jobId));

    function render(jobId, data) {
        const el = document.querySelector(`.llm-job[data-job-id="${jobId}"]`);
        if (!el) return;
        const statusEl = el.querySelector('.llm-job__status');
        const fillEl = el.querySelector('.llm-job__fill');
        const headEl = el.querySelector('.llm-job__head strong');
        if (statusEl && data.status) statusEl.textContent = data.status;
        if (fillEl && typeof data.ratio === 'number') {
            fillEl.style.width = (Math.min(1, Math.max(0, data.ratio)) * 100).toFixed(0) + '%';
        }
        if (data.done) {
            el.classList.remove('is-pending');
            el.classList.add(data.error ? 'is-error' : 'is-done');
            if (data.error) {
                let errEl = el.querySelector('.llm-job__error');
                if (!errEl) {
                    errEl = document.createElement('p');
                    errEl.className = 'llm-job__error';
                    el.appendChild(errEl);
                }
                errEl.textContent = data.error;
            }
            pending.delete(jobId);
            // Когда последняя задача завершилась — мягко обновим страницу,
            // чтобы перерисовать список Ollama-моделей.
            if (pending.size === 0) {
                setTimeout(() => window.location.reload(), 1500);
            }
        }
    }

    async function tick() {
        for (const jobId of Array.from(pending)) {
            try {
                const resp = await fetch(`/llm/jobs/${jobId}`);
                if (!resp.ok) continue;
                const data = await resp.json();
                render(jobId, data);
            } catch (_) { /* network blip */ }
        }
        if (pending.size > 0) {
            setTimeout(tick, 1500);
        }
    }
    tick();
})();
