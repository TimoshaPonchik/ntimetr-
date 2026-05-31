(function () {
    const timer = document.getElementById('quiz-timer');
    if (!timer) return;

    const startedRaw = timer.dataset.started || '';
    const startedAt = startedRaw ? new Date(startedRaw) : new Date();
    if (Number.isNaN(startedAt.getTime())) return;

    const limitSeconds = parseInt(timer.dataset.limit || '0', 10) || 0;
    const finishForm = document.getElementById('auto-finish-form');

    function pad(n) { return n < 10 ? '0' + n : '' + n; }

    function fmt(totalSeconds) {
        totalSeconds = Math.max(0, totalSeconds);
        const h = Math.floor(totalSeconds / 3600);
        const m = Math.floor((totalSeconds % 3600) / 60);
        const s = totalSeconds % 60;
        if (h > 0) return h + ':' + pad(m) + ':' + pad(s);
        return pad(m) + ':' + pad(s);
    }

    let stopped = false;

    function tick() {
        if (stopped) return;
        const now = new Date();
        const elapsed = Math.max(0, Math.floor((now - startedAt) / 1000));

        if (limitSeconds > 0) {
            const remaining = limitSeconds - elapsed;
            timer.textContent = fmt(remaining);

            // Цветовые состояния: < 25% времени — warning; < 10% — danger.
            timer.classList.remove('is-warning', 'is-danger');
            if (remaining <= Math.max(10, limitSeconds * 0.10)) {
                timer.classList.add('is-danger');
            } else if (remaining <= limitSeconds * 0.25) {
                timer.classList.add('is-warning');
            }

            if (remaining <= 0) {
                stopped = true;
                timer.textContent = '00:00';
                if (finishForm) finishForm.submit();
            }
        } else {
            timer.textContent = fmt(elapsed);
        }
    }

    tick();
    setInterval(tick, 1000);
})();
