/* Writing pages: article TOC from h2/h3, and the category filter on the index. */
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

    // Index filter: chips are real links, so without JS they open category pages.
    var chips = document.querySelector('.w-chips[data-filter]');
    var rows = document.querySelectorAll('#w-years .w-row');
    if (chips && rows.length) {
        chips.addEventListener('click', function (e) {
            var chip = e.target.closest('a[data-cat]');
            if (!chip || e.metaKey || e.ctrlKey || e.shiftKey) return;
            e.preventDefault();
            var cat = chip.dataset.cat;
            chips.querySelectorAll('a').forEach(function (c) { c.classList.toggle('is-on', c === chip); });
            rows.forEach(function (r) { r.hidden = cat !== 'all' && r.dataset.category !== cat; });
            document.querySelectorAll('#w-years .w-year').forEach(function (y) {
                y.hidden = !y.querySelector('.w-row:not([hidden])');
            });
        });
    }
})();
