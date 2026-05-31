// Страница «Проверка теста»: AJAX-перегенерация вопросов без перезагрузки.
(function () {
    const list = document.querySelector('.review-list');
    if (!list || list.dataset.canEdit !== '1') return;
    const sessionId = list.dataset.sessionId;

    async function regenerate(item, textarea, btn) {
        const qid = item.dataset.questionId;
        const note = (textarea.value || '').trim();
        const oldLabel = btn.textContent;
        btn.disabled = true;
        btn.textContent = 'Запросили у LLM...';

        try {
            const fd = new FormData();
            fd.append('note', note);
            const resp = await fetch(
                `/review/${sessionId}/regenerate/${qid}`,
                {
                    method: 'POST',
                    body: fd,
                    headers: {
                        'Accept': 'application/json',
                        'X-Requested-With': 'XMLHttpRequest',
                    },
                },
            );
            const raw = await resp.text();
            let data = null;
            try {
                data = JSON.parse(raw);
            } catch (_) {
                data = null;
            }
            if (!resp.ok || !data || !data.ok) {
                const msg = (data && data.error) ? data.error : `HTTP ${resp.status}`;
                alert('Не удалось перегенерировать: ' + msg);
                return;
            }
            rerenderQuestion(item, data.question);
            textarea.value = '';
        } catch (err) {
            alert('Сеть недоступна или сервер не отвечает: ' + err.message);
        } finally {
            btn.disabled = false;
            btn.textContent = oldLabel;
        }
    }

    list.querySelectorAll('[data-regen-form]').forEach((box) => {
        const textarea = box.querySelector('textarea[name="note"]');
        const btn = box.querySelector('[data-regen-submit]');
        if (!textarea || !btn) return;
        btn.addEventListener('click', () => {
            const item = box.closest('.review-item');
            if (!item) return;
            regenerate(item, textarea, btn);
        });
        textarea.addEventListener('keydown', (e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                e.preventDefault();
                btn.click();
            }
        });
    });

    function rerenderQuestion(item, q) {
        item.querySelector('.review-item__question').textContent = q.question_text;
        const ol = item.querySelector('.review-item__options');
        ol.innerHTML = '';
        for (const opt of q.options) {
            const li = document.createElement('li');
            if (opt === q.correct_answer) {
                li.classList.add('is-correct');
                li.textContent = opt + ' ';
                const tag = document.createElement('span');
                tag.className = 'tag tag--success';
                tag.textContent = 'верный';
                li.appendChild(tag);
            } else {
                li.textContent = opt;
            }
            ol.appendChild(li);
        }
        const src = item.querySelector('.review-item__source');
        if (src) {
            src.innerHTML = `Источник: <strong>${q.source_file || '—'}</strong>` +
                (q.source_page ? `, стр. ${q.source_page}` : '') +
                (q.source_quote ? `<br><em>«${q.source_quote}»</em>` : '');
        }
        // Заметка
        let noteEl = item.querySelector('.review-item__note');
        if (q.review_note) {
            if (!noteEl) {
                noteEl = document.createElement('p');
                noteEl.className = 'review-item__note';
                noteEl.innerHTML = `<span class="muted">Замечание методиста:</span> `;
                item.insertBefore(noteEl, item.querySelector('.review-item__regen'));
            }
            noteEl.innerHTML = `<span class="muted">Замечание методиста:</span> ${q.review_note}`;
        }
        // Счётчик перегенераций
        const head = item.querySelector('.review-item__head');
        let counter = head.querySelector('.review-item__regenerations');
        if (!counter) {
            counter = document.createElement('span');
            counter.className = 'tag tag--ghost review-item__regenerations';
            head.appendChild(counter);
        }
        counter.textContent = `перегенераций: ${q.regenerated_count}`;
    }
})();
