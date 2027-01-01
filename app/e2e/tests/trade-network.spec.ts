import { expect, test } from "@playwright/test";

import { expectHeading, expectNoException, openApp, RENDER_TIMEOUT } from "./helpers";

test.beforeEach(async ({ page }) => {
  await openApp(page, "/trade_network");
  await expectHeading(page, "Global Economic Network");
  await expect(page.locator(".network .node").first()).toBeVisible({ timeout: RENDER_TIMEOUT });
  await expect(page.getByTestId("stPlotlyChart")).toHaveCount(2);
});

test("direct navigation loads the latest year and the partner limit controls the graph", async ({ page }) => {
  const graph = page.locator(".network");
  await expect(graph.locator("#coverage")).toContainText("reporting exporters");
  await expect(graph.locator("#current")).toHaveText(await graph.locator("#last").innerText());
  await page.getByRole("combobox", { name: "Top partners" }).click();
  await page.getByRole("option", { name: "5", exact: true }).click();
  await expect(graph.locator(".node")).toHaveCount(6);
  await expect(graph.locator(".edge:not(.indirect)")).toHaveCount(5);
  await expectNoException(page);
});

test("choosing an arrow updates the comparison, then a country changes the focus", async ({ page }) => {
  const graph = page.locator(".network");
  const flow = graph.locator('.edge:not(.indirect)[aria-pressed="false"]').first();
  await flow.hover();
  const tooltip = graph.getByRole("tooltip");
  await expect(tooltip).toContainText("→");
  const [exporter, importer] = (await tooltip.innerText()).split(" · ")[0].split(" → ");
  await flow.click();
  await expect(page.getByRole("heading", { name: `${exporter} ↔ ${importer}` })).toBeVisible();
  await expect(graph.locator("#to")).toHaveText(`To ${importer}`);
  const country = graph.locator("#nodes").getByRole("button", { name: `${importer} ·` });
  const code = await country.getAttribute("data-code");
  await country.click();
  await expect(graph.locator("#focus")).toHaveText(importer);
  await expect(page.getByRole("combobox", { name: "Country" })).toHaveValue(`${importer} (${code})`);
  await expectNoException(page);
});

test("playback updates locally, then syncs the year and direction with the charts", async ({ page }) => {
  const graph = page.locator(".network");
  const year = graph.locator("#current");
  const latest = await year.innerText();
  await graph.getByRole("button", { name: /Play/ }).click();
  await expect(year).not.toHaveText(latest);
  await expect(page.getByRole("heading", { name: `Export destinations · ${latest}` })).toBeVisible();
  await graph.getByRole("button", { name: /Pause/ }).click();
  const paused = await year.innerText();
  await expect(page.getByRole("heading", { name: `Export destinations · ${paused}` })).toBeVisible();
  await graph.getByRole("slider", { name: "Trade year" }).press("End");
  await expect(page.getByRole("heading", { name: `Export destinations · ${latest}` })).toBeVisible();
  await page.getByRole("combobox", { name: "Trade flow" }).click();
  await page.getByRole("option", { name: "Imports" }).click();
  await expect(page.getByRole("heading", { name: `Import origins · ${latest}` })).toBeVisible();
  await expect(graph.locator("#to")).toHaveText(`To ${await graph.locator("#focus").innerText()}`);
  await page.getByRole("combobox", { name: "Color by" }).click();
  await page.getByRole("option", { name: "Trade community" }).click();
  await expect(graph.locator("#legend")).toContainText("community", { timeout: RENDER_TIMEOUT });
  await expectNoException(page);
});

test("users can hide partner links, zoom, drag and reset the layout", async ({ page }) => {
  const graph = page.locator(".network");
  const indirect = graph.locator(".indirect");
  await expect(indirect.first()).toBeVisible();
  await graph.getByRole("checkbox", { name: "Partner links" }).uncheck();
  await expect(indirect).toHaveCount(0);
  await graph.getByRole("button", { name: "Zoom in" }).click();
  await expect(graph.locator("#viewport")).toHaveAttribute("transform", /scale\(1\.25\)/);
  const focus = graph.locator(".node circle").first();
  await focus.hover();
  const box = (await focus.boundingBox())!;
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 60, box.y + box.height / 2, { steps: 6 });
  await page.mouse.up();
  await expect.poll(async () => (await focus.boundingBox())!.x).toBeGreaterThan(box.x + 45);
  await graph.getByRole("button", { name: "Reset view" }).click();
  await expect(graph.locator("#viewport")).toHaveAttribute("transform", /scale\(1\)/);
  await expect.poll(async () => (await focus.boundingBox())!.x).toBeLessThan(box.x + 20);
  await expectNoException(page);
});
