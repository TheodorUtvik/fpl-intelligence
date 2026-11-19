/**
 * FPL Intelligence - Editorial Motion & Interaction Polish
 * Lightweight, zero-dependency clientside helpers:
 *   1. Live Plotly theme synchronization (window.fplSyncPlotlyTheme)
 *   2. Unobtrusive keyboard shortcuts (1-5, d, /, Escape)
 *   3. My Team KPI change flash observer (.kpi-flash)
 *   4. Mobile inspector smooth reveal on player token selection
 */
(function () {
  'use strict';

  function prefersReducedMotion() {
    return (
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches
    );
  }

  function currentTheme() {
    var root = document.documentElement;
    return root.getAttribute('data-theme') || 'light';
  }

  function isVisible(el) {
    if (!el) return false;
    var style = window.getComputedStyle(el);
    return style.display !== 'none' && style.visibility !== 'hidden' && el.offsetParent !== null;
  }

  // ── 1. Live Plotly Theme Sync ──────────────────────────────────────────────

  function readThemeTokens() {
    var styles = window.getComputedStyle(document.documentElement);
    return {
      ink: styles.getPropertyValue('--ink').trim() || '#14130f',
      ink3: styles.getPropertyValue('--ink-3').trim() || '#6e6c64',
      grid: styles.getPropertyValue('--chart-grid').trim() || '#e0daca',
      rule: styles.getPropertyValue('--rule').trim() || '#d6d1c2',
      bgElev: styles.getPropertyValue('--bg-elev').trim() || '#fbf9f3',
    };
  }

  function syncSinglePlot(el, tokens, theme, force) {
    if (!el || !window.Plotly || typeof window.Plotly.relayout !== 'function') {
      return;
    }
    if (!el._fullLayout && !el.layout) {
      return;
    }
    if (!force && el.dataset && el.dataset.fplTheme === theme) {
      return;
    }

    try {
      var update = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        'font.color': tokens.ink3,
        'xaxis.gridcolor': tokens.grid,
        'xaxis.linecolor': tokens.rule,
        'xaxis.tickfont.color': tokens.ink3,
        'yaxis.gridcolor': tokens.grid,
        'yaxis.linecolor': tokens.rule,
        'yaxis.tickfont.color': tokens.ink3,
        'legend.font.color': tokens.ink3,
        'hoverlabel.bgcolor': tokens.bgElev,
        'hoverlabel.bordercolor': tokens.rule,
        'hoverlabel.font.color': tokens.ink,
      };

      if (el.layout && el.layout.xaxis && el.layout.xaxis.title) {
        update['xaxis.title.font.color'] = tokens.ink3;
      }
      if (el.layout && el.layout.yaxis && el.layout.yaxis.title) {
        update['yaxis.title.font.color'] = tokens.ink3;
      }

      window.Plotly.relayout(el, update);
      if (window.Plotly.Plots && typeof window.Plotly.Plots.resize === 'function') {
        window.Plotly.Plots.resize(el);
      }

      // Keep bar value labels legible on matte dark surfaces
      if (Array.isArray(el.data) && typeof window.Plotly.restyle === 'function') {
        var textIndices = [];
        for (var i = 0; i < el.data.length; i++) {
          var trace = el.data[i];
          if (trace && trace.textfont && trace.textfont.color) {
            textIndices.push(i);
          }
        }
        if (textIndices.length > 0) {
          window.Plotly.restyle(el, { 'textfont.color': tokens.ink }, textIndices);
        }
      }

      if (el.dataset) {
        el.dataset.fplTheme = theme;
      }
    } catch (_) {
      // Ignore transient relayout failures during Dash unmount/remount
    }
  }

  function syncAllPlots(themeArg, force) {
    if (!window.Plotly) return;
    var theme = themeArg || currentTheme();
    var tokens = readThemeTokens();
    var plots = document.querySelectorAll('.js-plotly-plot');
    for (var i = 0; i < plots.length; i++) {
      syncSinglePlot(plots[i], tokens, theme, force);
    }
  }

  window.fplSyncPlotlyTheme = function (theme) {
    syncAllPlots(theme || currentTheme(), true);
  };

  // Debounced observer for newly mounted Plotly charts & data-theme attribute flips
  var plotSyncTimer = null;
  function schedulePlotSync(force) {
    if (plotSyncTimer) {
      window.clearTimeout(plotSyncTimer);
    }
    plotSyncTimer = window.setTimeout(function () {
      plotSyncTimer = null;
      syncAllPlots(currentTheme(), Boolean(force));
    }, 80);
  }

  // ── 2. Unobtrusive Keyboard Shortcuts ──────────────────────────────────────

  var NAV_SHORTCUTS = {
    '1': 'nav-home',
    '2': 'nav-top50',
    '3': 'nav-optimizer',
    '4': 'nav-my-team',
    '5': 'nav-results',
  };

  function isEditableTarget(target) {
    if (!target) return false;
    var tag = target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
      return true;
    }
    if (target.isContentEditable) {
      return true;
    }
    return Boolean(target.closest && target.closest('[contenteditable="true"], [contenteditable=""]'));
  }

  function bindShortcuts() {
    if (window._fplShortcutsBound) return;
    window._fplShortcutsBound = true;

    document.addEventListener('keydown', function (event) {
      if (event.ctrlKey || event.metaKey || event.altKey) {
        return;
      }

      var key = event.key;
      var active = document.activeElement;
      var editing = isEditableTarget(event.target);

      // Escape: blur active search/input, or dismiss My Team selection
      if (key === 'Escape') {
        if (editing && active && typeof active.blur === 'function') {
          active.blur();
          return;
        }
        var closeBtn = document.getElementById('mt-close-btn');
        var hasSelection =
          Boolean(document.querySelector('#mt-pitch .mt-selected')) ||
          Boolean(document.querySelector('.mt-confirm-bar'));
        if (closeBtn && isVisible(closeBtn) && (hasSelection || closeBtn.closest('#mt-panel'))) {
          closeBtn.click();
        }
        return;
      }

      // All other shortcuts are suppressed inside form fields
      if (editing) {
        return;
      }

      // 1-5: SPA route navigation via sidebar links
      if (Object.prototype.hasOwnProperty.call(NAV_SHORTCUTS, key)) {
        var navLink = document.getElementById(NAV_SHORTCUTS[key]);
        if (navLink) {
          event.preventDefault();
          navLink.click();
        }
        return;
      }

      // d: toggle light/dark editorial theme
      if (key === 'd' || key === 'D') {
        var mobileToggle = document.getElementById('mobile-theme-toggle');
        var desktopToggle = document.getElementById('theme-toggle');
        var toggleBtn = isVisible(mobileToggle)
          ? mobileToggle
          : desktopToggle || mobileToggle;
        if (toggleBtn) {
          event.preventDefault();
          toggleBtn.click();
        }
        return;
      }

      // /: focus active page search input
      if (key === '/') {
        var searchIds = ['mt-player-search', 'top50-search'];
        for (var i = 0; i < searchIds.length; i++) {
          var input = document.getElementById(searchIds[i]);
          if (input && isVisible(input)) {
            event.preventDefault();
            input.focus();
            if (typeof input.select === 'function' && input.value) {
              input.select();
            }
            return;
          }
        }
      }
    });
  }

  // ── 3. My Team KPI Change Flash Observer ───────────────────────────────────

  var kpiState = {
    node: null,
    initialized: false,
    values: Object.create(null),
  };

  function inspectMtKpis() {
    var container = document.getElementById('mt-kpis');
    if (!container) {
      kpiState.node = null;
      kpiState.initialized = false;
      kpiState.values = Object.create(null);
      return;
    }

    if (kpiState.node !== container) {
      kpiState.node = container;
      kpiState.initialized = false;
      kpiState.values = Object.create(null);
    }

    var cards = container.querySelectorAll('.kpi');
    if (!cards.length) {
      return;
    }

    var reduced = prefersReducedMotion();
    var nextValues = Object.create(null);

    for (var i = 0; i < cards.length; i++) {
      var labelEl = cards[i].querySelector('.kpi-label');
      var valueEl = cards[i].querySelector('.kpi-value');
      if (!valueEl) continue;

      var key = (labelEl ? labelEl.textContent : String(i)).trim();
      var text = (valueEl.textContent || '').trim();
      nextValues[key] = text;

      if (
        kpiState.initialized &&
        !reduced &&
        Object.prototype.hasOwnProperty.call(kpiState.values, key) &&
        kpiState.values[key] !== text
      ) {
        triggerKpiFlash(valueEl);
      }
    }

    kpiState.values = nextValues;
    kpiState.initialized = true;
  }

  function triggerKpiFlash(el) {
    el.classList.remove('kpi-flash');
    // Restart animation cleanly on rapid consecutive updates
    void el.offsetWidth;
    el.classList.add('kpi-flash');
    if (el._fplFlashTimer) {
      window.clearTimeout(el._fplFlashTimer);
    }
    el._fplFlashTimer = window.setTimeout(function () {
      el.classList.remove('kpi-flash');
      el._fplFlashTimer = null;
    }, 450);
  }

  // ── 4. Mobile Inspector Smooth Reveal ──────────────────────────────────────

  function bindMobileInspectorReveal() {
    if (window._fplMobileRevealBound) return;
    window._fplMobileRevealBound = true;

    document.addEventListener(
      'click',
      function (event) {
        if (window.innerWidth > 1200) return;
        var target = event.target;
        if (!target || !target.closest) return;
        var token = target.closest('[data-pid]');
        if (!token || !token.closest('#mt-pitch')) return;

        window.setTimeout(function () {
          var inspector = document.querySelector('.mt-selection-card');
          if (!inspector || typeof inspector.scrollIntoView !== 'function') return;
          inspector.scrollIntoView({
            behavior: prefersReducedMotion() ? 'auto' : 'smooth',
            block: 'nearest',
          });
        }, 60);
      },
      { passive: true }
    );
  }

  // ── Bootstrap Observers (Idempotent) ───────────────────────────────────────

  function initObservers() {
    if (window._fplMotionObserversBound) return;
    window._fplMotionObserversBound = true;

    // Watch root data-theme changes so Plotly charts always track active theme
    var themeObserver = new MutationObserver(function (mutations) {
      for (var i = 0; i < mutations.length; i++) {
        if (mutations[i].attributeName === 'data-theme') {
          schedulePlotSync(true);
          break;
        }
      }
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });

    // Watch body subtree for newly mounted Plotly plots and #mt-kpis updates
    var domObserver = new MutationObserver(function (mutations) {
      var sawPlot = false;
      var sawKpi = false;

      for (var i = 0; i < mutations.length; i++) {
        var m = mutations[i];
        var targetEl =
          m.target && m.target.nodeType === 1
            ? m.target
            : m.target && m.target.parentElement;

        if (targetEl && (targetEl.id === 'mt-kpis' || (targetEl.closest && targetEl.closest('#mt-kpis')))) {
          sawKpi = true;
        }

        if (m.addedNodes && m.addedNodes.length) {
          for (var j = 0; j < m.addedNodes.length; j++) {
            var node = m.addedNodes[j];
            if (!node || node.nodeType !== 1) continue;
            if (
              (node.classList &&
                (node.classList.contains('js-plotly-plot') ||
                  node.classList.contains('main-svg') ||
                  node.classList.contains('plot-container'))) ||
              (node.querySelector && node.querySelector('.js-plotly-plot'))
            ) {
              sawPlot = true;
            }
            if (node.id === 'mt-kpis' || (node.querySelector && node.querySelector('#mt-kpis'))) {
              sawKpi = true;
            }
          }
        }
      }

      if (sawPlot) {
        schedulePlotSync(false);
      }
      if (sawKpi) {
        inspectMtKpis();
      }
    });

    if (document.body) {
      domObserver.observe(document.body, {
        childList: true,
        subtree: true,
        characterData: true,
      });
    }

    inspectMtKpis();
    if (currentTheme() === 'dark') {
      schedulePlotSync(true);
    }
  }

  function boot() {
    bindShortcuts();
    bindMobileInspectorReveal();
    initObservers();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot, { once: true });
  } else {
    boot();
  }

  window.addEventListener(
    'load',
    function () {
      if (currentTheme() === 'dark') {
        schedulePlotSync(true);
      }
    },
    { once: true }
  );
})();
