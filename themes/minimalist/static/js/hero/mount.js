/* Mounts the resume visual modules (js/vis/<id>.js) on project pages, without resume.js.
   Load order: card.js, this file, then the module. Mounting waits for DOMContentLoaded. */
(function () {
    'use strict';
    var RSVis = window.RSVis = window.RSVis || { mods: {} };
    RSVis.register = function (id, mount) { RSVis.mods[id] = mount; };
    var reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    function openCard(id) {
        var el = document.getElementById('card-' + id);
        if (el) { el.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' }); }
    }
    document.addEventListener('DOMContentLoaded', function () {
        document.querySelectorAll('.rs-vis:not([data-mounted])').forEach(function (el) {
            var mod = RSVis.mods[el.getAttribute('data-vis')];
            var holder = el.querySelector('.rs-vis-data');
            if (!mod || !holder) { return; }
            var data;
            try { data = JSON.parse(holder.textContent); } catch (err) { console.error('visual data', err); return; }
            el.setAttribute('data-mounted', '1');
            mod(el, data, { reduceMotion: reduce, openCard: openCard });
        });
    });
}());
