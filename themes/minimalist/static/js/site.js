/* Site behaviour: theme toggle, reveal/draw fallback, tickers, flow dots, TOC, progress. */
(function () {
    'use strict';
    var root = document.documentElement;
    var reduce = matchMedia('(prefers-reduced-motion: reduce)');
    var nativeView = window.CSS && CSS.supports('animation-timeline: view()');
    var nativeScroll = window.CSS && CSS.supports('animation-timeline: scroll()');
    var motionOk = function () { return !reduce.matches; };

    // Scheme picker. window.siteScheme is set in base.html before first paint.
    var picker = document.getElementById('scheme');
    if (picker && window.siteScheme) {
        var sun = picker.querySelector('.scheme-sun');
        var choices = picker.querySelectorAll('[data-scheme]');
        var showScheme = function () {
            window.siteScheme.apply();
            var mode = window.siteScheme.mode(), shown = root.dataset.theme;
            choices.forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.scheme === mode || b.dataset.scheme === shown)); });
            // The sun in the header icon sits where the scheme belongs in the day.
            var at = { mint: [5, 14.5], white: [13, 9], sepia: [21, 14.5], night: [13, 9] }[shown] || [13, 9];
            sun.setAttribute('cx', at[0]); sun.setAttribute('cy', at[1]);
        };
        choices.forEach(function (b) {
            b.addEventListener('click', function () {
                try { localStorage.setItem('scheme', b.dataset.scheme); }
                catch (e) { /* storage blocked: the choice lasts for this page only */ window.siteScheme.mode = function () { return b.dataset.scheme; }; }
                showScheme();
            });
        });
        document.addEventListener('click', function (e) { if (!picker.contains(e.target)) picker.open = false; });
        picker.addEventListener('keydown', function (e) { if (e.key === 'Escape') { picker.open = false; picker.querySelector('summary').focus(); } });
        matchMedia('(prefers-color-scheme: dark)').addEventListener('change', showScheme);
        setInterval(showScheme, 60000); // a page left open changes with the day
        showScheme();
    }

    // Reduced-motion changes at runtime.
    function syncMotion() { root.classList.toggle('motion-ok', motionOk()); }
    if (reduce.addEventListener) reduce.addEventListener('change', syncMotion);

    // Once-only "in view" class: fallback for .reveal and .draw without native timelines.
    var once = function (sel, opts, fn) {
        var els = document.querySelectorAll(sel);
        if (!els.length || !('IntersectionObserver' in window)) { els.forEach(function (e) { e.classList.add('is-in'); }); return; }
        var io = new IntersectionObserver(function (entries) {
            entries.forEach(function (en) {
                if (!en.isIntersecting) return;
                en.target.classList.add('is-in');
                if (fn) fn(en.target);
                io.unobserve(en.target);
            });
        }, opts);
        els.forEach(function (e) { io.observe(e); });
    };
    if (!nativeView) {
        once('.reveal', { threshold: 0.15 });
        once('.draw', { threshold: 0.3 });
    }

    // Number ticker: final value is already in the text.
    once('[data-tick]', { threshold: 0.6 }, function (el) {
        if (!motionOk()) return;
        var final = el.textContent;
        var m = final.match(/-?[\d,]*\.?\d+/);
        if (!m) return;
        var to = parseFloat(m[0].replace(/,/g, ''));
        var dec = (m[0].split('.')[1] || '').length;
        var start = performance.now(), dur = 700;
        (function step(now) {
            var t = Math.min(1, (now - start) / dur), e = 1 - Math.pow(1 - t, 3);
            var v = (to * e).toFixed(dec);
            if (m[0].indexOf(',') > -1) v = Number(v).toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
            el.textContent = final.replace(m[0], v);
            if (t < 1) { requestAnimationFrame(step); } else { el.textContent = final; }
        })(start);
    });

    // Pause flow dots while their svg is offscreen.
    var dots = document.querySelectorAll('.flow-dot');
    if (dots.length && 'IntersectionObserver' in window) {
        var svgs = new Set();
        dots.forEach(function (d) { var s = d.closest('svg'); if (s) svgs.add(s); });
        var pio = new IntersectionObserver(function (entries) {
            entries.forEach(function (en) {
                en.target.querySelectorAll('.flow-dot').forEach(function (d) { d.classList.toggle('is-paused', !en.isIntersecting); });
            });
        });
        svgs.forEach(function (s) { pio.observe(s); });
    }

    // Sticky TOC highlight.
    var links = document.querySelectorAll('nav.toc a[href^="#"]');
    if (links.length && 'IntersectionObserver' in window) {
        var byId = {};
        links.forEach(function (a) { byId[decodeURIComponent(a.getAttribute('href').slice(1))] = a; });
        var heads = Object.keys(byId).map(function (id) { return document.getElementById(id); }).filter(Boolean);
        var tio = new IntersectionObserver(function (entries) {
            entries.forEach(function (en) {
                if (!en.isIntersecting) return;
                links.forEach(function (a) { a.classList.remove('is-active'); });
                byId[en.target.id].classList.add('is-active');
            });
        }, { rootMargin: '0px 0px -70% 0px' });
        heads.forEach(function (h) { tio.observe(h); });
    }

    // Reading progress fallback.
    var bar = document.querySelector('.progress');
    if (bar && !nativeScroll) {
        var tick = false;
        var update = function () {
            var h = root.scrollHeight - innerHeight;
            bar.style.transform = 'scaleX(' + (h > 0 ? Math.min(1, scrollY / h) : 0) + ')';
            tick = false;
        };
        addEventListener('scroll', function () { if (!tick) { tick = true; requestAnimationFrame(update); } }, { passive: true });
        update();
    }
})();
