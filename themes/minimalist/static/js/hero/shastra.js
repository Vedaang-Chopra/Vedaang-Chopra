/* SHASTRA hero: Replay lights the three stages in order. Without motion it jumps to the final state. */
(function () {
    'use strict';
    var f = document.querySelector('[data-hero="shastra"]');
    if (!f) { return; }
    var stages = f.querySelectorAll('.sh-stage');
    var btn = f.querySelector('.sh-replay');
    var timers = [];
    function setUpTo(k) { stages.forEach(function (s, i) { s.classList.toggle('on', i <= k); }); }
    btn.addEventListener('click', function () {
        timers.forEach(clearTimeout);
        timers = [];
        if (matchMedia('(prefers-reduced-motion: reduce)').matches) { setUpTo(stages.length); return; }
        setUpTo(-1);
        stages.forEach(function (s, i) { timers.push(setTimeout(function () { setUpTo(i); }, 600 * (i + 1))); });
    });
    setUpTo(stages.length);
}());
