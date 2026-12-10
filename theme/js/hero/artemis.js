/* ARTEMIS hero: the ladder. Columns rise once when the figure scrolls into view (motion on only);
   focus or hover on a column prints its meaning. Final state is the default, so no motion means no change. */
(function () {
    'use strict';
    var f = document.querySelector('[data-hero="artemis"]');
    if (!f) { return; }
    var out = f.querySelector('.pj-read');
    var rungs = f.querySelectorAll('.ar-rung');
    function say(r) { out.textContent = r ? r.getAttribute('data-gloss') : out.getAttribute('data-default'); }
    say(null);
    rungs.forEach(function (r) {
        ['focus', 'mouseenter'].forEach(function (ev) { r.addEventListener(ev, function () { say(r); }); });
        ['blur', 'mouseleave'].forEach(function (ev) { r.addEventListener(ev, function () { say(null); }); });
    });
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches && 'IntersectionObserver' in window) {
        f.classList.add('is-armed');
        var io = new IntersectionObserver(function (es) {
            if (!es[0].isIntersecting) { return; }
            f.classList.add('is-in');
            io.disconnect();
        }, { threshold: 0.3 });
        io.observe(f);
    }
}());
