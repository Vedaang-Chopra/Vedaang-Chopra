/* Writing pages: article TOC from h2/h3, and the topic filter and series figure on the index. */
(function () {
    'use strict';

    function slugify(s) {
        return s.toLowerCase().replace(/[^\w\s-]/g, '').trim().replace(/\s+/g, '-') || 'section';
    }

    // Article TOC. Needs 3 or more h2.
    var prose = document.querySelector('.a-prose');
    var wrap = document.querySelector('.a-toc');
    if (prose && wrap) {
        var heads = prose.querySelectorAll('h2, h3');
        var h2count = prose.querySelectorAll('h2').length;
        if (h2count >= 3) {
            var used = {};
            var ul = document.createElement('ul');
            heads.forEach(function (h) {
                if (!h.id) {
                    var base = slugify(h.textContent), id = base, n = 2;
                    while (used[id] || document.getElementById(id)) id = base + '-' + n++;
                    h.id = id;
                }
                used[h.id] = true;
                var li = document.createElement('li');
                if (h.tagName === 'H3') li.className = 'toc-h3';
                var a = document.createElement('a');
                a.href = '#' + h.id;
                a.textContent = h.textContent;
                li.appendChild(a);
                ul.appendChild(li);
            });
            wrap.querySelector('nav.toc').appendChild(ul);
            wrap.hidden = false;
            // Open on wide screens (CSS hides the summary there), collapsed otherwise.
            var det = wrap.querySelector('details');
            var wide = matchMedia('(min-width: 1200px)');
            var sync = function () { det.open = wide.matches; };
            sync();
            if (wide.addEventListener) wide.addEventListener('change', sync);
        }
    }

    // Index filter: tabs are real anchors, so without JS they jump to the topic.
    var nav = document.querySelector('.w-filter');
    if (nav) {
        var tabs = nav.querySelectorAll('a[data-topic]');
        var sections = document.querySelectorAll('#writing-list > [data-topic]');
        var show = function (topic) {
            tabs.forEach(function (t) {
                var on = t.dataset.topic === topic;
                t.classList.toggle('is-on', on);
                if (on) t.setAttribute('aria-current', 'true'); else t.removeAttribute('aria-current');
            });
            sections.forEach(function (s) { s.hidden = topic !== 'all' && s.dataset.topic !== topic; });
        };
        nav.addEventListener('click', function (e) {
            var tab = e.target.closest('a[data-topic]');
            if (!tab || e.metaKey || e.ctrlKey || e.shiftKey) return;
            e.preventDefault();
            show(tab.dataset.topic);
            history.replaceState(null, '', tab.dataset.topic === 'all' ? location.pathname : tab.hash);
            if (nav.getBoundingClientRect().top <= 0) document.getElementById('writing-list').scrollIntoView();
        });
        tabs.forEach(function (t) { if (t.hash === location.hash && location.hash) show(t.dataset.topic); });
    }

    // Series panel: hovering or focusing a part lights the stage it explains.
    var fig = document.querySelector('.w-lead-fig');
    document.querySelectorAll('.w-lead a[data-stage]').forEach(function (a) {
        var row = a.closest('li');
        var on = function () { fig.dataset.on = a.dataset.stage; };
        var off = function () { delete fig.dataset.on; };
        row.addEventListener('mouseenter', on); row.addEventListener('mouseleave', off);
        a.addEventListener('focus', on); a.addEventListener('blur', off);
    });
})();
