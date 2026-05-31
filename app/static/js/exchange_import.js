// Подсказка: какой xlsx выбран перед отправкой формы.
(function () {
    const input = document.getElementById('xlsx-input');
    const hint = document.getElementById('xlsx-hint');
    if (!input || !hint) return;

    function fmtBytes(n) {
        if (n < 1024) return n + ' Б';
        if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' КБ';
        return (n / (1024 * 1024)).toFixed(2) + ' МБ';
    }

    input.addEventListener('change', () => {
        const f = input.files && input.files[0];
        if (!f) {
            hint.textContent = 'Файл не выбран.';
            return;
        }
        hint.replaceChildren(
            document.createTextNode('Выбран: '),
            Object.assign(document.createElement('strong'), { textContent: f.name }),
            document.createTextNode(' (' + fmtBytes(f.size) + '). Можно нажимать «Импортировать».'),
        );
    });
})();
