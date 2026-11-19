/**
 * My Team 0ms clientside interaction wiring (Dash 4 set_props).
 *
 * Replaces 150ms dcc.Interval polling with a single idempotently bound
 * delegated click and keyboard listener on document.
 */
(function () {
    if (window._mtDelegatedBound) {
        return;
    }
    window._mtDelegatedBound = true;

    function setStoreProps(id, data) {
        if (window.dash_clientside && typeof window.dash_clientside.set_props === 'function') {
            window.dash_clientside.set_props(id, { data: data });
        }
    }

    function dispatchSelect(token) {
        if (!token || !token.dataset) {
            return;
        }
        var pid = Number(token.dataset.pid);
        if (!Number.isFinite(pid)) {
            return;
        }
        setStoreProps('mt-click-relay', { pid: pid, ts: Date.now() });
    }

    function dispatchClose() {
        if (!document.getElementById('mt-pitch')) {
            return;
        }
        setStoreProps('mt-close-relay', { ts: Date.now() });
    }

    document.addEventListener('click', function (event) {
        var target = event.target;
        if (!target || typeof target.closest !== 'function') {
            return;
        }
        var token = target.closest('#mt-pitch [data-pid]');
        if (token) {
            dispatchSelect(token);
            return;
        }
        if (target.closest('#mt-close-btn')) {
            dispatchClose();
        }
    });

    document.addEventListener('keydown', function (event) {
        var target = event.target;
        if (!target || typeof target.closest !== 'function') {
            return;
        }
        if (event.key === 'Enter' || event.key === ' ') {
            var token = target.closest('#mt-pitch [data-pid]');
            if (token) {
                event.preventDefault();
                dispatchSelect(token);
            }
            return;
        }
        if (event.key === 'Escape') {
            var tag = (target.tagName || '').toUpperCase();
            if (tag === 'SELECT') {
                return;
            }
            if (document.querySelector('#mt-pitch .mt-selected')) {
                dispatchClose();
            }
        }
    });
})();
