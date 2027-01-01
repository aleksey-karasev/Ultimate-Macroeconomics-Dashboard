import { expect, test } from "@playwright/test";

import { expectHeading, expectNoException, gotoNav, openApp, RENDER_TIMEOUT } from "./helpers";

/**
 * Market + regional data pages (Yahoo Finance, Crypto, FRED states, Eurostat
 * NUTS-2). Each reads its own Postgres tables and draws Plotly charts on load,
 * so the assertions confirm a chart actually renders — not just the heading.
 */
const CHART_PAGES: { nav: string; heading: string | RegExp }[] = [
  { nav: "Yahoo Finance", heading: "Yahoo Finance Dashboard" },
  { nav: "Crypto", heading: "Crypto (Binance) Dashboard" },
  { nav: "United States (FRED)", heading: /Regional Statistics \(FRED\)/ },
  { nav: "European Union (Eurostat)", heading: /Regional Statistics \(Eurostat\)/ },
];

for (const { nav, heading } of CHART_PAGES) {
  test(`"${nav}" renders its heading and a chart`, async ({ page }) => {
    await openApp(page);
    await gotoNav(page, nav);
    await expectHeading(page, heading);
    await expect(page.getByTestId("stPlotlyChart").first()).toBeVisible({
      timeout: RENDER_TIMEOUT,
    });
    await expectNoException(page);
  });
}

test("Crypto keeps coin colours when a coin is removed and reselected", async ({ page }) => {
  await openApp(page);
  await gotoNav(page, "Crypto");
  const trend = page.locator(".st-key-binance_crypto_trend_line");
  const labels = trend.locator(".legendtext");
  await expect(labels.first()).toBeVisible({ timeout: RENDER_TIMEOUT });
  const coins = await labels.allTextContents();
  // Plotly hides the legend when only one coin remains in the CI dataset.
  const colours = () =>
    trend.locator(".scatterlayer .js-line").evaluateAll((lines) =>
      lines.map((line) => getComputedStyle(line).stroke),
    );
  const initial = await colours();
  expect(initial).toHaveLength(coins.length);

  await page.getByRole("button", { name: `Remove ${coins[0]}`, exact: true }).click();
  await expect.poll(colours).toEqual(initial.slice(1));
  await page.getByRole("combobox", { name: "Select coins (max 15)" }).fill(coins[0]);
  await page.getByRole("option", { name: coins[0], exact: true }).click();
  await expect(labels).toHaveText(coins);
  await expect.poll(colours).toEqual(initial);
  await expectNoException(page);
});
