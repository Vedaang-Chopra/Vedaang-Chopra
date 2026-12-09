/* Finance hero: four-slide stepper. Each slide lights its bars in the histogram. Without script all slides show. */
(function () {
    'use strict';
    var f = document.querySelector('[data-hero="finance"]');
    if (!f) { return; }
    var slides = f.querySelectorAll('.fi-slide');
    var bars = f.querySelectorAll('.fi-bar');
    var live = f.querySelector('.fi-live');
    var i = 0;
    function show(n, say) {
        i = Math.max(0, Math.min(slides.length - 1, n));
        var lit = slides[i].getAttribute('data-bars').split(',');
        slides.forEach(function (s, k) { s.classList.toggle('on', k === i); });
        bars.forEach(function (b) { b.classList.toggle('on', lit.indexOf(b.getAttribute('data-i')) > -1); });
        f.querySelector('.fi-prev').disabled = i === 0;
        f.querySelector('.fi-next').disabled = i === slides.length - 1;
        if (say) { live.textContent = slides[i].textContent; }
    }
    f.querySelector('.fi-prev').addEventListener('click', function () { show(i - 1, true); });
    f.querySelector('.fi-next').addEventListener('click', function () { show(i + 1, true); });
    show(0, false);
}());
