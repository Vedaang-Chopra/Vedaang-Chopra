/* AR hero: steps the phone through its four illustrated frames. Auto-advances only when motion is allowed,
   and stops on the first hover, focus or click. Without script all four frames show. */
(function () {
    'use strict';
    var f = document.querySelector('[data-hero="ar"]');
    if (!f) { return; }
    var frames = f.querySelectorAll('.ar-frame');
    var out = f.querySelector('.ar-count');
    var i = 0, timer = null;
    function show(n) {
        i = (n + frames.length) % frames.length;
        frames.forEach(function (e, k) { e.classList.toggle('on', k === i); });
        out.textContent = 'Frame ' + (i + 1) + ' of ' + frames.length;
    }
    function stop() { if (timer) { clearInterval(timer); timer = null; } }
    f.querySelector('.ar-next').addEventListener('click', function () {
        stop();
        out.setAttribute('aria-live', 'polite');
        show(i + 1);
    });
    show(0);
    if (document.documentElement.classList.contains('motion-ok')) {
        timer = setInterval(function () { show(i + 1); }, 3200);
        ['mouseenter', 'focusin'].forEach(function (ev) { f.addEventListener(ev, stop); });
    }
}());
