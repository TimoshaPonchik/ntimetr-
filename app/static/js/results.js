(function () {
    document.querySelectorAll('.flag-btn').forEach(btn => {
        btn.addEventListener('click', async () => {
            const url = btn.dataset.flagUrl;
            const currently = btn.dataset.flagged === '1';
            const desired = !currently;
            const msg = btn.parentElement.querySelector('.review__flag-msg');

            btn.disabled = true;
            try {
                const resp = await fetch(url, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ flagged: desired }),
                });
                if (!resp.ok) throw new Error('HTTP ' + resp.status);
                const data = await resp.json();
                if (data && data.ok) {
                    btn.dataset.flagged = data.flagged ? '1' : '0';
                    btn.classList.toggle('is-active', !!data.flagged);
                    btn.textContent = data.flagged
                        ? 'Снять отметку «недостоверно»'
                        : 'Фактологическая ошибка';
                    const item = btn.closest('.review__item');
                    if (item) item.classList.toggle('review__item--flagged', !!data.flagged);

                    // Бейдж рядом с заголовком
                    const head = item && item.querySelector('.review__meta');
                    if (head) {
                        let badge = head.querySelector('.badge--flag');
                        if (data.flagged && !badge) {
                            badge = document.createElement('span');
                            badge.className = 'badge badge--flag';
                            badge.textContent = 'Помечено как недостоверное';
                            head.appendChild(badge);
                        } else if (!data.flagged && badge) {
                            badge.remove();
                        }
                    }

                    if (msg) {
                        msg.hidden = false;
                        msg.textContent = data.flagged
                            ? 'Вопрос помечен как недостоверный.'
                            : 'Отметка снята.';
                        setTimeout(() => { msg.hidden = true; }, 2400);
                    }
                }
            } catch (err) {
                if (msg) {
                    msg.hidden = false;
                    msg.textContent = 'Не удалось сохранить отметку.';
                }
            } finally {
                btn.disabled = false;
            }
        });
    });
})();
