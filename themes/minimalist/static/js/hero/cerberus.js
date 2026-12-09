/* CERBERUS hero: question chips light patches (illustration only); the slider shows real recall@5 by vector size. */
(function () {
    'use strict';
    var f = document.querySelector('[data-hero="cerberus"]');
    if (!f) { return; }
    var cells = f.querySelectorAll('.ce-cell');
    var chips = f.querySelectorAll('.ce-q .chip');
    var say = f.querySelector('.ce-patches');
    function light(chip) {
        var raw = JSON.parse(chip.getAttribute('data-cells'));
        var keep = raw === 'all' ? null : raw.map(function (rc) { return rc.join(','); });
        var n = 0;
        cells.forEach(function (c) {
            var on = keep === null || keep.indexOf(c.getAttribute('data-rc')) > -1;
            c.classList.toggle('on', on);
            if (on) { n += 1; }
        });
        chips.forEach(function (b) { b.setAttribute('aria-pressed', b === chip ? 'true' : 'false'); });
        say.textContent = 'Question: ' + chip.textContent + ' ' + n + ' of 48 patches lit. Illustration only.';
    }
    chips.forEach(function (b) { b.addEventListener('click', function () { light(b); }); });
    light(chips[0]);

    var r5 = JSON.parse(f.getAttribute('data-r5'));
    var range = f.querySelector('input[type=range]');
    function size() {
        var d = r5[+range.value];
        f.querySelector('.ce-dim').textContent = d.dim;
        f.querySelector('.ce-i2t').style.width = d.i2t + '%';
        f.querySelector('.ce-t2i').style.width = d.t2i + '%';
        f.querySelector('.ce-i2t-v').textContent = d.i2t_shown;
        f.querySelector('.ce-t2i-v').textContent = d.t2i_shown;
        f.querySelector('#ce-r5').textContent = 'At ' + d.dim + ' dimensions, recall@5 is ' + d.i2t_shown + ' image to text and ' + d.t2i_shown + ' text to image.';
    }
    range.addEventListener('input', size);
    size();
}());
