/* CAD hero: the repair loop. A timer lights the four steps while the figure is in view and motion is on;
   the button steps by hand in every mode. Turn text updates; the live region speaks only on button use. */
(function () {
    'use strict';
    var f = document.querySelector('[data-hero="cad"]');
    if (!f) { return; }
    var nodes = f.querySelectorAll('.cd-node');
    var turnEl = f.querySelector('.cd-turn');
    var live = f.querySelector('.cd-live');
    var names = ['generate', 'execute', 'compare', 'repair'];
    var turn = 1, step = 0, timer = null;
    function show(speak) {
        nodes.forEach(function (n, i) { n.classList.toggle('on', i === step); });
        turnEl.textContent = 'Turn ' + turn;
        if (speak) { live.textContent = 'Turn ' + turn + ' of at most 3, step ' + (step + 1) + ', ' + names[step]; }
    }
    function advance(speak) {
        step = (step + 1) % 4;
        if (step === 0) { turn = turn % 3 + 1; }
        show(speak);
    }
    f.querySelector('.cd-step').addEventListener('click', function () { advance(true); });
    var motion = matchMedia('(prefers-reduced-motion: reduce)');
    function run(on) {
        if (timer) { clearInterval(timer); timer = null; }
        if (on && !motion.matches) { timer = setInterval(function () { advance(false); }, 900); }
    }
    if ('IntersectionObserver' in window) {
        new IntersectionObserver(function (es) { run(es[0].isIntersecting); }).observe(f);
    }
    show(false);
}());
