---
name: editorial-dash-motion-ux
description: >-
  Motion UI, micro-interaction, accessibility, and responsive UX craft specification
  for FPL Intelligence. Strictly preserves the warm-paper / near-black Claude editorial
  design system while applying Emil Kowalski motion engineering, Impeccable editorial
  polish, Vercel web-design accessibility rules, and Plotly Dash 4 best practices.
---

# Editorial Motion UI & UX Skill — FPL Intelligence (Dash 4)

Use this skill whenever editing CSS (`app/assets/custom.css`), clientside JS (`app/assets/*.js`),
or Dash layouts/components (`app/app.py`, `app/components/*.py`, `app/pages/*.py`).

---

## 1. Non-Negotiable Design DNA ("Claude Editorial" Aesthetic)

Preserve these visual foundations strictly — never introduce generic SaaS gradients,
bouncy springs, glassmorphism bloat, or hardcoded hex colors in Python:

- **Palette tokens (CSS custom properties only; zero inline hex styles in Python):**
  - Light mode (`:root, [data-theme='light']`): warm paper `--bg: #f6f3ec`, `--bg-elev: #fbf9f3`,
    `--bg-inset: #efeadd`, `--hl: #fffced`, ink ramp `--ink: #14130f` → `--ink-4: #a5a298`,
    hairlines `--rule: #d6d1c2`, `--rule-soft: #e6e1d3`, `--chart-grid: #e0daca`.
  - Dark mode (`[data-theme='dark']` on `<html>`): matte ink `--bg: #0c0c0d`, `--bg-elev: #141417`,
    `--bg-inset: #08080a`, `--hl: #1e1d16`, ink ramp `--ink: #ecebe4` → `--ink-4: #5a5852`,
    hairlines `--rule: #26262b`, `--rule-soft: #1a1a1e`, `--chart-grid: #1e1e23`.
  - Semantic `oklch()` accents: `--accent: oklch(0.56 0.14 150)` (pitch green),
    `--good: oklch(0.58 0.13 150)`, `--bad: oklch(0.58 0.16 25)`, `--warn: oklch(0.72 0.13 70)`.
- **Typography:**
  - `--font-sans`: Inter (body 13px, `-0.005em` tracking).
  - `--font-serif`: Instrument Serif (`.page-title`, featured hero callouts).
  - `--font-mono`: JetBrains Mono with tabular numerals (`tnum`, `zero`) for every metric,
    eyebrow, table number, price, GW badge, and `.kbd` hint.
- **Elevation & Borders:** Flat surface contrast + crisp uniform `1px solid var(--rule)` hairlines.
  No card drop-shadows (shadows reserved strictly for floating pitch tokens & overlays), and
  **no thick colored left accent/tick bars** on alerts, toasts, or banners.
- **Alert Hierarchy:** Keep `.alert-info` calm neutral paper, `.alert-warning` soft ochre advisory,
  and `.alert-danger` (fault/validation errors) unmistakably distinct with terracotta tint/border/text
  plus an inline mono `Error` pill (`.alert-fault-tag`).
- **Editorial Copy Restraint:**
  - **No pulsing live dots** or idle continuous animations at rest.
  - **No em-dashes (`—`)** in visible UI copy (use middots `·`, colons, hyphens, or plain sentences).

---

## 2. Motion Engineering Principles (Emil Kowalski / Impeccable)

### Frequency & Restraint Rule
Every animation must explain a spatial relationship, confirm tactile input, or soften a jarring swap.
- **High-frequency actions** (table row hover, search filtering, tab switches, checkbox toggles):
  **0ms–100ms** or instant color/border change. Never delay frequent workflows.
- **Tactile press feedback:** Buttons and pitch tokens respond on `:active` with subtle compression
  (`transform: scale(0.97); transition: transform 100ms var(--ease-out)`).
- **Reveals, drawers, panels, inline confirmations:** **180ms–260ms** max. Never exceed `300ms`
  for interactive UI feedback.
- **Never re-animate unchanged siblings:** On My Team mutations (captain change, bench swap,
  wildcard toggle, validation error), do NOT replay the full-pitch cascade. Only animate on initial
  mount or subtly highlight the single changed player/KPI cell (`--accent-soft` fade over `420ms`).

### Easing Tokens (Never raw `ease` or `ease-in`)
```css
--ease-out: cubic-bezier(0.23, 1, 0.32, 1);       /* Enter, drawers, hover lift, press settle */
--ease-in-out: cubic-bezier(0.77, 0, 0.175, 1);   /* In-place morphs & theme crossfades */
```
Never use elastic/bounce curves (`cubic-bezier` with `y > 1`) — editorial instrumentation settles cleanly.

### GPU-Only & Modern CSS Primitives
- Animate only `transform`, `opacity`, and lightweight `background-color` / `border-color`.
- Use **`@starting-style`** for zero-JS entrance transitions on Dash-mounted drawers, inline
  confirmations, and status toasts (`opacity: 0; transform: translateY(4px)` → resting state).
- **Touch-Safe Hover Guard:** Wrap all `:hover` transform/elevation lifts inside:
  ```css
  @media (hover: hover) and (pointer: fine) {
    .mt-player:hover { transform: translateY(-2px) scale(1.05); z-index: 6; }
  }
  ```
- **Mandatory Reduced Motion Path:** Always include `@media (prefers-reduced-motion: reduce)`
  disabling transforms, staggers, and shimmers while preserving crisp focus rings and instant state clarity.

---

## 3. Plotly Dash 4 Integration Rules

1. **True SPA Navigation:** Always use `dcc.Link` (never `html.A`) for internal routes so Dash's
   client-side router swaps pages without full browser reload or dark-mode flash.
2. **Zero-FOUC Theme Persistence:**
   - Set `data-theme` and `color-scheme` on `document.documentElement` (`<html>`), NOT `#app-root`.
   - Read `localStorage.getItem('fpl-theme')` (fallback `prefers-color-scheme`) in an inline
     `<script>` inside `app.index_string` `<head>` before first paint.
   - Re-theme all visible Plotly charts clientside via `Plotly.relayout()` across `.js-plotly-plot`
     nodes on theme toggle — zero server roundtrip, zero beige flash.
3. **Dash 4 Native `--Dash-*` CSS Tokens:**
   Map all 14 Dash 4 component tokens (`--Dash-Fill-Interactive-Strong`, `--Dash-Fill-Interactive-Weak`,
   `--Dash-Fill-Inverse-Strong`, `--Dash-Fill-Primary-Hover`, `--Dash-Fill-Primary-Active`,
   `--Dash-Fill-Disabled`, `--Dash-Stroke-Strong`, `--Dash-Stroke-Weak`, `--Dash-Text-Primary`,
   `--Dash-Text-Strong`, `--Dash-Text-Weak`, `--Dash-Text-Disabled`, `--Dash-Shading-Strong`,
   `--Dash-Shading-Weak`) directly to our `:root` and `[data-theme='dark']` variables so `dcc.Dropdown`,
   `dcc.Slider`, `dcc.Input`, and `dcc.Checklist` match seamlessly in both modes.
4. **0ms Clientside Click Wiring (No Polling):**
   Use a single idempotently guarded delegated click listener (`window._mtDelegatedBound`) calling
   `window.dash_clientside.set_props('mt-click-relay', { data: { pid, ts: Date.now() } })` instead of
   `dcc.Interval` polling. Keep a single server-side writer per `dcc.Store` to avoid Dash 4 duplicate
   callback issues, and always guard dynamic button callbacks with `if not n_clicks: return dash.no_update`.
5. **Non-Jumping Loading UX:**
   - Use `dcc.Loading(delay_show=250, overlay_style={"visibility": "visible", "opacity": 0.45, "transition": "opacity 150ms ease"})`
     so fast callbacks never flicker and slow operations (ILP solve, live FPL import) preserve layout
     height without CLS jump.
   - Use `.shimmer` editorial skeleton blocks for initial async tables/charts.

---

## 4. Accessibility & Responsive Standards (Vercel Web Design Guidelines)

- **Focus Rings:** Every interactive control (`.nav-item`, buttons, links, tabs, `<summary>`,
  `.mt-player`, `.mt-bench-token`, inputs) MUST have a clear `:focus-visible` ring:
  `outline: 2px solid var(--accent); outline-offset: 2px;`.
- **Honest Cursors:** Only show `cursor: pointer` on actually interactive elements — never on
  non-clickable table rows.
- **Sticky Chrome & Scroll Safety:** Sticky headers (`#topbar`) must sit directly in the scroll
  container (not nested inside an un-heighted wrapper) with `backdrop-filter: blur(8px)` and
  translucent `color-mix(in oklch, var(--bg) 88%, transparent)`.
- **Responsive Grids & Tables:**
  - Never hardcode side-by-side inline `display: flex` for multi-card layouts; use CSS grid classes
    (`.grid-2`, `.opt-grid`, `.mt-team-grid`) that stack cleanly below `1024px` / `1200px`.
  - Wrap every wide `table.data` in `.table-scroll` (`overflow-x: auto; -webkit-overflow-scrolling: touch`)
    so `.card { overflow: hidden }` never silently clips columns on tablet/mobile.
  - Keep `#theme-toggle` accessible at every viewport width (never `display: none` on mobile).
- **Keyboard Ergonomics:** Support unobtrusive shortcuts (ignored when focus is inside `input`,
  `textarea`, `select`, or `[contenteditable]`): `1`–`5` view switching, `d` toggle theme,
  `/` focus active search input, `Esc` dismiss active inspector/panel.
