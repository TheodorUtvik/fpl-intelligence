# Club badges

The original full-colour club badges are from [football-logos.cc](https://football-logos.cc/england/). Club marks belong to their respective owners. Assets are served locally by Dash and use the shared `club-badge-img` styling.

Added for the 2026/27 promoted clubs:

| FPL code | Club | Source | Original PNG |
| --- | --- | --- | --- |
| COV | Coventry City | [Club page](https://football-logos.cc/england/coventry-city/) | [PNG](https://assets.football-logos.cc/logos/england/700x700/coventry-city.55d64bcc.png) |
| HUL | Hull City | [Club page](https://football-logos.cc/england/hull-city/) | [PNG](https://assets.football-logos.cc/logos/england/700x700/hull-city.ca756d94.png) |
| IPS | Ipswich Town | [Club page](https://football-logos.cc/england/ipswich/) | [PNG](https://assets.football-logos.cc/logos/england/700x700/ipswich.b79854fa.png) |

The promoted clubs use the source's original 700×700 transparent PNGs, downloaded on 5 October 2026. The provider's SVG download endpoints were unavailable; these PNGs preserve the same full-colour crests and scale cleanly at the app's badge sizes.

When new clubs appear in `data/raw/fpl_teams.parquet`, add their local asset and short-code mapping in `app/components/club_badge.py`. Prefer the source page's SVG download, with an original transparent PNG as fallback.
