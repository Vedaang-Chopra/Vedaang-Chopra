/* Hero canvas: an agent trace. Columns are steps; a verifier pulse walks one path and marks each node checked. */
(function () {
    var cv = document.getElementById('hero-trace');
    if (!cv || !cv.getContext) return;
    var cx = cv.getContext('2d'), C = 6, R = 5, nodes = [], out = {};
    var rm = matchMedia('(prefers-reduced-motion: reduce)'), narrow = matchMedia('(max-width: 700px)');
    var W = 0, H = 0, inView = true, last = 0, raf = 0, ink, acc;
    var path = [], pos = 0, hold = 0;

    var seed = 7;
    function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }
    for (var c = 0; c < C; c++) for (var r = 0; r < R; r++) {
        nodes.push({ c: c, r: r, x: (c + .5) / C + (rnd() - .5) * .06, y: (r + .5) / R + (rnd() - .5) * .1, chk: 0 });
    }
    function id(c, r) { return c * R + r; }
    nodes.forEach(function (n, i) {
        if (n.c === C - 1) return;
        var t = [n.r], d = rnd() < .5 ? -1 : 1;
        if (n.r + d >= 0 && n.r + d < R) t.push(n.r + d);
        out[i] = t.map(function (r) { return id(n.c + 1, r); });
    });

    function newPath() {
        var i = id(0, Math.floor(rnd() * R));
        path = [i];
        while (out[i]) { i = out[i][Math.floor(rnd() * out[i].length)]; path.push(i); }
        pos = 0; hold = 0;
    }
    function colors() {
        var s = getComputedStyle(cv);
        ink = s.getPropertyValue('--ink-3').trim() || '#888';
        acc = s.getPropertyValue('--accent').trim() || '#1f4fa8';
    }
    function size() {
        var b = cv.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2);
        W = b.width; H = b.height;
        cv.width = Math.round(W * d); cv.height = Math.round(H * d);
        cx.setTransform(d, 0, 0, d, 0, 0);
    }
    function pt(i) { return [nodes[i].x * W, nodes[i].y * H]; }

    function draw() {
        cx.clearRect(0, 0, W, H);
        cx.lineWidth = 1; cx.strokeStyle = ink; cx.fillStyle = ink;
        cx.globalAlpha = .5;
        nodes.forEach(function (n, i) {
            (out[i] || []).forEach(function (j) {
                var a = pt(i), b = pt(j);
                cx.beginPath(); cx.moveTo(a[0], a[1]); cx.lineTo(b[0], b[1]); cx.stroke();
            });
        });
        cx.globalAlpha = 1;
        nodes.forEach(function (n, i) {
            var p = pt(i);
            cx.beginPath(); cx.arc(p[0], p[1], 3, 0, 6.2832); cx.fill();
            if (n.chk > 0) {
                cx.globalAlpha = n.chk; cx.strokeStyle = acc; cx.lineWidth = 1.5;
                cx.beginPath(); cx.arc(p[0], p[1], 3 + 4 * n.chk, 0, 6.2832); cx.stroke();
                cx.globalAlpha = 1; cx.strokeStyle = ink; cx.lineWidth = 1;
            }
        });
        var k = Math.min(Math.floor(pos), path.length - 2);
        if (k >= 0) {
            var a = pt(path[k]), b = pt(path[k + 1]), f = Math.min(pos - k, 1);
            cx.strokeStyle = acc; cx.lineWidth = 2;
            cx.beginPath(); cx.moveTo(a[0], a[1]); cx.lineTo(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f); cx.stroke();
            cx.fillStyle = acc;
            cx.beginPath(); cx.arc(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, 4, 0, 6.2832); cx.fill();
        }
    }

    function step(dt) {
        nodes.forEach(function (n) { if (n.chk > 0) n.chk = Math.max(0, n.chk - dt / 6); });
        if (pos >= path.length - 1) { hold += dt; if (hold > .8) newPath(); }
        else pos += dt / .9;
        for (var i = 0; i <= Math.min(Math.floor(pos), path.length - 1); i++) nodes[path[i]].chk = 1;
    }
    function loop(now) {
        raf = requestAnimationFrame(loop);
        if (now - last < 50) return;
        step(Math.min((now - last) / 1000, .2)); last = now; draw();
    }
    function still() {
        newPath(); pos = 3.4; step(0); draw();
    }
    function sync() {
        cancelAnimationFrame(raf); raf = 0;
        size(); colors();
        var save = navigator.connection && navigator.connection.saveData;
        if (rm.matches || narrow.matches || save) { nodes.forEach(function (n) { n.chk = 0; }); still(); return; }
        draw();
        if (inView && !document.hidden) { last = performance.now(); raf = requestAnimationFrame(loop); }
    }

    newPath();
    sync();
    addEventListener('resize', sync);
    document.addEventListener('visibilitychange', sync);
    [rm, narrow].forEach(function (m) { if (m.addEventListener) m.addEventListener('change', sync); });
    var tg = document.getElementById('theme-toggle');
    if (tg) tg.addEventListener('click', function () { setTimeout(function () { colors(); if (!raf) draw(); }, 30); });
    if ('IntersectionObserver' in window) {
        new IntersectionObserver(function (e) { inView = e[0].isIntersecting; sync(); }).observe(cv);
    }
})();
