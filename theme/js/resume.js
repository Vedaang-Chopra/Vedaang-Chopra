/* Resume page: skill picker (dims what does not use the skill, links to what does) and the rail highlight.
   The page is complete without this script. */
(function () {
    'use strict';
    var root = document.querySelector('.cv');
    var found = document.getElementById('cv-found');
    var buttons = root.querySelectorAll('[data-skill]');

    function pick(btn) {
        var on = btn && btn.getAttribute('aria-pressed') !== 'true';
        root.querySelectorAll('.hit').forEach(function (el) { el.classList.remove('hit'); });
        buttons.forEach(function (b) { b.setAttribute('aria-pressed', on && b === btn ? 'true' : 'false'); });
        root.classList.toggle('is-picked', !!on);
        found.textContent = '';
        if (!on) return;
        var places = new Map();
        root.querySelectorAll('[data-skills~="' + btn.dataset.skill + '"]').forEach(function (el) {
            el.classList.add('hit');
            var d = el.closest('details.more');
            if (d) d.open = true;
            var owner = el.closest('[data-name]');
            places.set(owner.id, owner.dataset.name);
        });
        found.append('Used in:');
        places.forEach(function (name, id) {
            var a = document.createElement('a');
            a.href = '#' + id;
            a.textContent = name;
            found.append(a);
        });
    }
    buttons.forEach(function (b) { b.addEventListener('click', function () { pick(b); }); });

    // Print shows everything: open every details, then put them back.
    var wasOpen = [];
    window.addEventListener('beforeprint', function () {
        root.querySelectorAll('details').forEach(function (d) { wasOpen.push([d, d.open]); d.open = true; });
    });
    window.addEventListener('afterprint', function () {
        wasOpen.forEach(function (x) { x[0].open = x[1]; });
        wasOpen = [];
    });

    var links = {};
    root.querySelectorAll('.cv-rail nav a').forEach(function (a) { links[a.hash.slice(1)] = a; });
    var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (en) {
            if (!en.isIntersecting) return;
            Object.keys(links).forEach(function (id) { links[id].removeAttribute('aria-current'); });
            links[en.target.id].setAttribute('aria-current', 'true');
        });
    }, { rootMargin: '-20% 0px -70% 0px' });
    root.querySelectorAll('.cv-main > section').forEach(function (s) { io.observe(s); });
})();
