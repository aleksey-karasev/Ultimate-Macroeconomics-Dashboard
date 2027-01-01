---
name: dashboard-e2e
description: Test Streamlit pages, navigation, Plotly charts and chat controls with the repository's Playwright suite. Use when changing dashboard interactions or diagnosing browser failures.
---

# Exercise the dashboard

Check the target at `http://localhost:8501/_stcore/health` or the corresponding endpoint under `BASE_URL`. The suite needs an already running dashboard with data. For an isolated fixture stack follow the `ui` job in `.github/workflows/ci.yml`. It uses `docker-compose.ci.yaml`, a separate download marker, `scripts/seed_test_data.py` and an app restart. The stubs cover health checks only. Fixed container names and ports can conflict with a running stack. Keep fixture seeding and volume cleanup confined to a disposable environment.

From the repository root, install missing dependencies and run the relevant specs.

```sh
cd app/e2e
pnpm install --frozen-lockfile
pnpm exec playwright install chromium
pnpm exec playwright test tests/dashboard.spec.ts --retries=0
```

Use `smoke` for the shell and disclaimer, `navigation` for the sidebar, `dashboard` for World Bank interactions, `trade-network` for D3 controls and linked charts, `data-pages` for market and regional charts, and `interactive` for chat, news and clustering. Run `pnpm exec playwright test --retries=0` for shared UI changes.

- Use `tests/helpers.ts` for `openApp`, `gotoNav`, `expectHeading` and `expectNoException`. Update `PAGES` with `app/core/dashboard.py` when a title or route changes.
- Wait for a visible result after each Streamlit rerun. Assert the intended chart, selection or state change as well as absence of `stException`. Prefer roles and test IDs over DOM positions or sleeps.
- Inspect the changed UI, including narrow layouts where relevant. Check failure screenshots in `test-results/`. To capture a trace, rerun the failing spec with `--trace on --workers=1`. Report the failing interaction, page and evidence. Distinguish fixture limitations from live inference or OCR coverage.
