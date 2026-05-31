(function () {
    const form = document.getElementById('generate-form');
    const overlay = document.getElementById('generating-overlay');
    if (!form || !overlay) return;

    const bar = document.getElementById('generating-bar');
    const pct = document.getElementById('generating-pct');
    const stage = document.getElementById('generating-stage');
    const eta = document.getElementById('generating-eta');

    const stages = [
        { until: 0.10, label: 'Готовим запрос и эмбеддинг...' },
        { until: 0.25, label: 'Поиск релевантных фрагментов в ChromaDB...' },
        { until: 0.55, label: 'Генерация вопросов языковой моделью...' },
        { until: 0.85, label: 'Дополняем недостающие вопросы...' },
        { until: 1.00, label: 'Валидация и сохранение в базу...' },
    ];

    function pickStage(p) {
        for (const s of stages) {
            if (p <= s.until) return s.label;
        }
        return stages[stages.length - 1].label;
    }

    function fmtSeconds(s) {
        s = Math.max(0, Math.round(s));
        if (s < 60) return s + ' с';
        const m = Math.floor(s / 60);
        const ss = s % 60;
        return m + ':' + (ss < 10 ? '0' + ss : ss);
    }

    form.addEventListener('submit', () => {
        const countEl = form.querySelector('[name="count"]');
        const optsEl = form.querySelector('[name="options_per_question"]');
        const llmEl = form.querySelector('[name="llm_model"]');

        const count = parseInt((countEl && countEl.value) || '10', 10);
        const options = parseInt((optsEl && optsEl.value) || '4', 10);
        const llm = (llmEl && llmEl.value) || 'saiga';

        // Грубая оценка: ~12 с/вопрос для saiga 8B на CPU + базовый оверхед.
        // Для большего числа вариантов — чуть дольше.
        const perQuestion = /saiga/i.test(llm) ? 12 : 14;
        const eta_seconds = Math.max(20, count * perQuestion * (options / 4));

        overlay.classList.remove('hidden');

        const startedAt = Date.now();
        let lastP = 0;
        const tick = () => {
            const elapsed = (Date.now() - startedAt) / 1000;
            // Асимптотический прогресс: подходит к 95% к ETA, никогда не перепрыгивает.
            const target = 1 - Math.exp(-elapsed / (eta_seconds * 0.55));
            const p = Math.min(0.95, Math.max(lastP, target * 0.95));
            lastP = p;
            const percent = Math.round(p * 100);
            bar.style.width = percent + '%';
            pct.textContent = percent + '%';
            stage.textContent = pickStage(p);
            const remain = Math.max(0, eta_seconds - elapsed);
            eta.textContent = remain > 0
                ? `Оценочное оставшееся время: ${fmtSeconds(remain)}`
                : 'Финализируем результаты...';
        };

        tick();
        setInterval(tick, 700);
    });
})();
