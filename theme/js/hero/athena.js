/* ATHENA hero: Replay lights the eight steps, then the scene loop. Selecting a step prints what it does.
   Without motion, Replay jumps straight to the final state. */
(function () {
    'use strict';
    var f = document.querySelector('[data-hero="athena"]');
    if (!f) { return; }
    var nodes = f.querySelectorAll('.at-node');
    var stops = f.querySelectorAll('.at-stop');
    var out = f.querySelector('.pj-read');
    var timers = [];
    function lit(k) {
        nodes.forEach(function (n, i) { n.classList.toggle('on', i <= k); });
        stops.forEach(function (s, i) { s.classList.toggle('on', k >= nodes.length + i); });
    }
    function select(n) {
        nodes.forEach(function (m) { m.classList.toggle('sel', m === n); m.setAttribute('aria-pressed', m === n ? 'true' : 'false'); });
        out.textContent = n.getAttribute('data-info');
    }
    nodes.forEach(function (n) {
        n.addEventListener('click', function () { select(n); });
        n.addEventListener('keydown', function (e) {
            if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(n); }
        });
    });
    out.textContent = out.getAttribute('data-default');
    f.querySelector('.at-replay').addEventListener('click', function () {
        timers.forEach(clearTimeout);
        timers = [];
        var total = nodes.length + stops.length;
        if (matchMedia('(prefers-reduced-motion: reduce)').matches) { lit(total); return; }
        lit(-1);
        for (var k = 0; k < total; k++) {
            (function (j) { timers.push(setTimeout(function () { lit(j); }, 420 * (j + 1))); })(k);
        }
    });
}());
