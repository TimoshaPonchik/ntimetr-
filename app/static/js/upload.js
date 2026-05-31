(function () {
    const form = document.getElementById('upload-form');
    const fileInput = document.getElementById('file-input');
    const folderInput = document.getElementById('folder-input');
    const fileList = document.getElementById('file-list');
    const folderList = document.getElementById('folder-list');
    const difficulty = document.getElementById('difficulty');

    const progress = document.getElementById('progress');
    const progressFill = document.getElementById('progress-fill');
    const progressText = document.getElementById('progress-text');
    const filesList = document.getElementById('files-progress');

    if (!form) return;

    // Параметры батча: подбираем компромисс между скоростью и риском 413/OOM.
    const MAX_FILES_PER_BATCH = 6;
    const MAX_BATCH_BYTES = 80 * 1024 * 1024; // 80 МБ

    function describeFiles(input, hintEl, isFolder) {
        if (!input.files || input.files.length === 0) {
            hintEl.textContent = isFolder ? 'Папка не выбрана' : 'Файлы не выбраны';
            return;
        }

        const supported = Array.from(input.files).filter(f => /\.(pdf|docx|txt)$/i.test(f.name));
        const total = input.files.length;

        if (isFolder) {
            const sample = input.files[0];
            const parts = (sample.webkitRelativePath || sample.name || '').split('/');
            const root = parts.length > 1 ? parts[0] : '(папка)';
            hintEl.textContent = `Папка «${root}»: ${supported.length} из ${total} файлов поддерживаются`;
        } else {
            hintEl.textContent = supported.length === 1
                ? supported[0].name
                : `Выбрано файлов: ${supported.length}${supported.length !== total ? ` (из ${total})` : ''}`;
        }
    }

    async function autodetectDifficulty(name) {
        if (!name) return;
        try {
            const resp = await fetch('/detect-difficulty', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name }),
            });
            if (!resp.ok) return;
            const data = await resp.json();
            if (data && data.difficulty && difficulty) {
                difficulty.value = data.difficulty;
            }
        } catch (_) { /* noop */ }
    }

    if (fileInput) {
        fileInput.addEventListener('change', () => describeFiles(fileInput, fileList, false));
    }

    if (folderInput) {
        folderInput.addEventListener('change', () => {
            describeFiles(folderInput, folderList, true);
            const sample = folderInput.files && folderInput.files[0];
            const parts = (sample && (sample.webkitRelativePath || sample.name) || '').split('/');
            if (parts.length > 1) autodetectDifficulty(parts[0]);
        });
    }

    function collectFiles() {
        const files = [];
        if (fileInput && fileInput.files) for (const f of fileInput.files) files.push(f);
        if (folderInput && folderInput.files) for (const f of folderInput.files) files.push(f);
        return files.filter(f => /\.(pdf|docx|txt)$/i.test(f.name));
    }

    function makeBatches(files) {
        const batches = [];
        let current = [];
        let currentBytes = 0;
        for (const f of files) {
            const sz = f.size || 0;
            // Если один файл сам по себе больше лимита — отдадим его батчем из одного файла.
            if (current.length >= MAX_FILES_PER_BATCH ||
                (current.length > 0 && currentBytes + sz > MAX_BATCH_BYTES)) {
                batches.push(current);
                current = [];
                currentBytes = 0;
            }
            current.push(f);
            currentBytes += sz;
        }
        if (current.length) batches.push(current);
        return batches;
    }

    function fmtBytes(b) {
        if (b < 1024) return b + ' Б';
        if (b < 1024 * 1024) return (b / 1024).toFixed(0) + ' КБ';
        return (b / (1024 * 1024)).toFixed(1) + ' МБ';
    }

    async function uploadBatch(batch, difficultyValue) {
        const formData = new FormData();
        for (const f of batch) formData.append('files', f);
        if (difficultyValue) formData.append('difficulty', difficultyValue);

        let resp;
        try {
            resp = await fetch('/upload', { method: 'POST', body: formData });
        } catch (err) {
            throw new Error('Сеть недоступна или сервер не отвечает.');
        }

        if (resp.status === 413) {
            throw new Error('Слишком большой запрос. Уменьшите размер папки или ' +
                            'увеличьте MAX_CONTENT_LENGTH_MB в .env.');
        }

        let data;
        const ct = resp.headers.get('content-type') || '';
        if (ct.includes('application/json')) {
            try { data = await resp.json(); } catch (_) { data = null; }
        } else {
            const text = await resp.text();
            if (!resp.ok) {
                throw new Error(`Сервер вернул HTTP ${resp.status}. ` +
                                (text ? text.substring(0, 200) : ''));
            }
        }

        if (!resp.ok) {
            const msg = (data && data.error) ||
                        `HTTP ${resp.status} ${resp.statusText || ''}`;
            throw new Error(msg);
        }
        if (!data || !data.job_id) {
            throw new Error('Сервер не вернул идентификатор задачи.');
        }
        return data;
    }

    function pollJobOnce(jobId) {
        return fetch(`/status/${jobId}`)
            .then(r => r.ok ? r.json() : null)
            .catch(() => null);
    }

    async function waitForJob(jobId, onProgress) {
        // Опрашиваем статус, пока job.done = true.
        // onProgress(data) вызывается на каждом тике для рендеринга UI.
        return new Promise((resolve) => {
            const tick = async () => {
                const data = await pollJobOnce(jobId);
                if (data) onProgress(data);
                if (data && data.done) {
                    resolve(data);
                    return;
                }
                setTimeout(tick, 800);
            };
            tick();
        });
    }

    function appendSkippedNote(skipped) {
        if (!skipped || !skipped.length) return;
        const note = document.createElement('li');
        note.classList.add('error');
        const left = document.createElement('span');
        left.textContent = `Пропущено: ${skipped.length} файлов`;
        const right = document.createElement('span');
        right.textContent = skipped.slice(0, 3).join(', ') + (skipped.length > 3 ? '…' : '');
        note.appendChild(left); note.appendChild(right);
        filesList.appendChild(note);
    }

    function renderBatchStatus(data, batchIdx, totalBatches, completedBatches) {
        // Прогресс по конкретному батчу + общий процент по батчам.
        const batchPct = Math.round((data.overall_ratio || 0) * 100);
        const overallPct = Math.round(
            ((completedBatches + (data.overall_ratio || 0)) / totalBatches) * 100
        );
        progressFill.style.width = overallPct + '%';
        progressText.textContent = data.error
            ? `Ошибка: ${data.error}`
            : `Пакет ${batchIdx + 1} из ${totalBatches}: ${batchPct}% · общий прогресс: ${overallPct}%`;

        for (const f of data.files || []) {
            // Один итем на файл; ищем по имени файла, чтобы не дублировать.
            let li = filesList.querySelector(`li[data-name="${CSS.escape(f.file_name)}"]`);
            if (!li) {
                li = document.createElement('li');
                li.dataset.name = f.file_name;
                const left = document.createElement('span');
                left.textContent = f.file_name;
                const right = document.createElement('span');
                li.appendChild(left); li.appendChild(right);
                filesList.appendChild(li);
            }
            li.classList.toggle('error', !!f.error);
            li.classList.toggle('done', !!f.done && !f.error);
            const right = li.lastChild;
            if (f.error) right.textContent = f.error;
            else if (f.done) right.textContent = `${f.chunks_count} чанков`;
            else right.textContent = `${f.stage} · ${Math.round((f.ratio || 0) * 100)}%`;
        }
    }

    form.addEventListener('submit', async (event) => {
        event.preventDefault();

        const files = collectFiles();
        if (files.length === 0) {
            alert('Выберите хотя бы один поддерживаемый файл (PDF, DOCX, TXT) либо папку.');
            return;
        }

        const totalBytes = files.reduce((s, f) => s + (f.size || 0), 0);
        const batches = makeBatches(files);
        const totalBatches = batches.length;
        const difficultyValue = difficulty ? (difficulty.value || '') : '';

        progress.classList.remove('hidden');
        progressFill.style.width = '2%';
        filesList.innerHTML = '';
        progressText.textContent = `Загружаем ${files.length} файлов (${fmtBytes(totalBytes)}), ` +
                                   `пакетов: ${totalBatches}...`;

        let hadFatalError = false;
        for (let i = 0; i < batches.length; i++) {
            try {
                progressText.textContent = `Пакет ${i + 1} из ${totalBatches}: загрузка на сервер...`;
                const upResp = await uploadBatch(batches[i], difficultyValue);
                appendSkippedNote(upResp.skipped);
                await waitForJob(
                    upResp.job_id,
                    (data) => renderBatchStatus(data, i, totalBatches, i),
                );
            } catch (err) {
                hadFatalError = true;
                progressText.textContent = `Пакет ${i + 1} из ${totalBatches} не загружен: ${err.message}`;
                // Прекращаем дальнейшие батчи, чтобы пользователь сразу увидел ошибку.
                break;
            }
        }

        if (!hadFatalError) {
            progressFill.style.width = '100%';
            progressText.textContent = 'Готово. Обновляем страницу...';
            setTimeout(() => window.location.reload(), 1000);
        }
    });
})();
