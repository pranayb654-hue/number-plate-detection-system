import path from "path";
import { expect, test } from "@playwright/test";

const SAMPLE_WHITE = path.resolve(
  __dirname,
  "../public/samples/syn_01_hsrp_white_mh12de1433.jpg"
);
const SAMPLE_BH = path.resolve(
  __dirname,
  "../public/samples/syn_04_bh_series_22bh4512ab.jpg"
);
const SCREENSHOT_DIR = path.resolve(__dirname, "../../docs/screenshots");

test.describe("BharatANPR Full-Stack E2E Workflow", () => {
  test("navigates across all tabs and runs real OpenCV + Tesseract detection & manual edit", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/");
    await expect(
      page.getByRole("heading", { name: /Automated Number Plate Detection/i })
    ).toBeVisible();

    // Check backend health online badge
    await expect(page.getByText("Online")).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "01_home_dashboard.png"), fullPage: true });

    // Click Upload Vehicle Image CTA -> goes to Detection Studio
    await page.getByRole("button", { name: /Upload Vehicle Image/i }).click();
    await expect(
      page.getByRole("heading", { name: /Number Plate Detection Studio/i })
    ).toBeVisible();

    // Upload file via hidden file input
    const fileInput = page.locator('input[type="file"]').first();
    await fileInput.setInputFiles(SAMPLE_WHITE);

    // Click DETECT NUMBER PLATE
    await page.getByRole("button", { name: /DETECT NUMBER PLATE/i }).click();

    // Wait for real OpenCV + Tesseract results
    await expect(page.getByText(/Successfully Detected|OCR Uncertain/i)).toBeVisible();
    await expect(page.getByText("MH12DE1433").first()).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "02_detection_results.png"), fullPage: true });

    // Copy button & Edit -> Confirm -> Reset flow
    await page.getByRole("button", { name: /Copy Number/i }).first().click();
    await expect(page.getByText("Copied")).toBeVisible();

    await page.getByRole("button", { name: /Edit Text/i }).first().click();
    const editBox = page.getByLabel("Edit extracted plate number");
    await editBox.fill("MH12DE9999");
    await page.getByRole("button", { name: /Confirm Correction/i }).click();
    await expect(page.getByText("User-Corrected Output")).toBeVisible();

    await page.getByRole("button", { name: /Reset/i }).first().click();
    await expect(page.getByText("Machine OCR Output")).toBeVisible();

    // Processing Workspace should reflect the active image stages
    await page.getByRole("button", { name: /Processing Workspace/i }).click();
    await expect(
      page.getByText(/Interactive Stage Comparator/i)
    ).toBeVisible();
    await expect(
      page.getByText(/Complete Processing Stage Gallery/i)
    ).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "03_processing_workspace.png"), fullPage: true });

    // Analytics & Evaluation
    await page.getByRole("button", { name: /Analytics & Evaluation/i }).click();
    await expect(
      page.getByText(/Live Session Telemetry/i)
    ).toBeVisible();
    await expect(
      page.getByText(/Detection Outcomes Breakdown/i)
    ).toBeVisible();
    await expect(
      page.getByText(/Ground-Truth Benchmark Evaluation/i)
    ).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "04_analytics_evaluation.png"), fullPage: true });

    // About Project
    await page.getByRole("button", { name: /About Project/i }).click();
    await expect(
      page.getByText(/Computer Vision Methodology/i)
    ).toBeVisible();
  });

  test("batch processing uploads multiple files and exports CSV/JSON", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/");
    await page.getByRole("button", { name: /Batch Processing/i }).first().click();

    const batchInput = page.locator('input[type="file"]').first();
    await batchInput.setInputFiles([SAMPLE_WHITE, SAMPLE_BH]);

    await page.getByRole("button", { name: /Process All Images/i }).click();
    await expect(page.getByRole("button", { name: /Export CSV/i })).toBeVisible();
    await expect(page.getByText("syn_01_hsrp_white_mh12de1433.jpg").nth(1)).toBeVisible();
    await expect(page.getByText("22BH4512AB").first()).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "05_batch_processing.png"), fullPage: true });

    const [csvDownload] = await Promise.all([
      page.waitForEvent("download"),
      page.getByRole("button", { name: /Export CSV/i }).click(),
    ]);
    expect(csvDownload.suggestedFilename()).toBe("anpr_batch_results.csv");

    const [jsonDownload] = await Promise.all([
      page.waitForEvent("download"),
      page.getByRole("button", { name: /Export JSON/i }).click(),
    ]);
    expect(jsonDownload.suggestedFilename()).toBe("anpr_batch_results.json");
  });

  test("mobile viewport renders cleanly with drawer navigation and theme toggle", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 375, height: 812 });
    await page.goto("/");

    await page.getByRole("button", { name: "Toggle color theme" }).click();
    await page.getByRole("button", { name: "Open navigation menu" }).click();
    await expect(page.getByRole("button", { name: "Close navigation menu" })).toBeVisible();
    await page.getByRole("button", { name: /About Project/i }).click();
    await expect(page.getByText(/Academic & Engineering Documentation/i)).toBeVisible();
  });
});
