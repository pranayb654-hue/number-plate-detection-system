import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright";

const BASE_URL = (process.env.E2E_URL || "http://127.0.0.1:3000").replace(/\/$/, "");
const REPO_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")), "..");
const REGRESSION_IMG = path.join(REPO_ROOT, "data", "test", "regression", "Screenshot 2026-12-20 103026.png");
const SYN_HSRP_IMG = path.join(REPO_ROOT, "data", "test", "synthetic", "syn_01_hsrp_white_mh12de1433.jpg");
const SYN_NEG_IMG = path.join(REPO_ROOT, "data", "test", "synthetic", "syn_14_no_plate_bumper_taillights.jpg");
const SHOT_DIR = path.join(REPO_ROOT, "data", "processed", "e2e_screenshots");

fs.mkdirSync(SHOT_DIR, { recursive: true });

function assert(cond, msg) {
  if (!cond) throw new Error(`E2E Assertion Failed: ${msg}`);
}

async function run() {
  const consoleErrors = [];
  const pageErrors = [];
  const httpErrors = [];

  let browser;
  try {
    browser = await chromium.launch({ headless: true });
  } catch {
    try {
      browser = await chromium.launch({ channel: "msedge", headless: true });
    } catch {
      browser = await chromium.launch({ channel: "chrome", headless: true });
    }
  }
  const context = await browser.newContext({ viewport: { width: 1440, height: 960 } });
  const page = await context.newPage();

  page.on("console", (msg) => {
    if (msg.type() === "error") {
      consoleErrors.push(msg.text());
    }
  });
  page.on("pageerror", (err) => {
    pageErrors.push(String(err));
  });
  page.on("response", (res) => {
    if (res.status() >= 500) {
      httpErrors.push(`${res.status()} ${res.url()}`);
    }
  });

  try {
    console.log(`[1/7] Opening ${BASE_URL} ...`);
    await page.goto(BASE_URL, { waitUntil: "networkidle", timeout: 45000 });
    await page.waitForSelector("text=BharatANPR", { timeout: 15000 });
    // Ensure backend online pill connects cleanly
    await page.waitForSelector("text=Vision Engine", { timeout: 15000 });
    await page.waitForSelector("text=Online", { timeout: 20000 });
    await page.screenshot({ path: path.join(SHOT_DIR, "01_home.png"), fullPage: true });

    console.log("[2/7] Navigating to Plate Detection & OCR + uploading Screenshot 2026-12-20 103026.png ...");
    await page.getByRole("button", { name: /Plate Detection & OCR/i }).click();
    const fileInput = page.locator('input[type="file"]').first();
    await fileInput.setInputFiles(REGRESSION_IMG);

    await page.getByRole("button", { name: /^DETECT NUMBER PLATE$/i }).click();
    await page.waitForSelector("text=Detected Plate Region #3", { timeout: 45000 });

    const bodyText = await page.textContent("body");
    assert(bodyText.includes("Detected Plate Region #1"), "Missing Plate #1 card");
    assert(bodyText.includes("Detected Plate Region #2"), "Missing Plate #2 card");
    assert(bodyText.includes("Detected Plate Region #3"), "Missing Plate #3 card");
    assert(bodyText.includes("All Generated OCR Preprocessing Variants"), "Missing 7+ OCR variants section");
    assert(bodyText.includes("Original Crop (Unrectified)"), "Missing unrectified original crop stage");
    assert(bodyText.includes("Fine-Tuned YOLO11n"), "Missing YOLO method badge");
    await page.screenshot({ path: path.join(SHOT_DIR, "02_regression_yolo.png"), fullPage: true });

    console.log("[3/7] Testing Edit Text -> Confirm Correction -> Reset & Compare YOLO vs OpenCV ...");
    await page.getByRole("button", { name: /Edit Text/i }).last().click();
    const editInput = page.getByLabel("Edit extracted plate number");
    await editInput.fill("MH04GD9996");
    await page.getByRole("button", { name: /Confirm Correction/i }).click();
    await page.waitForSelector("text=User-Corrected Output", { timeout: 5000 });
    await page.getByRole("button", { name: /^Reset$/i }).click();
    await page.waitForSelector("text=Machine OCR Output", { timeout: 5000 });

    await page.getByRole("button", { name: /COMPARE YOLO11n VS OPENCV CONTOUR/i }).click();
    await page.waitForSelector("text=Computer Vision Detection Comparison (YOLO11n ONNX vs. OpenCV Contour)", { timeout: 45000 });
    await page.screenshot({ path: path.join(SHOT_DIR, "03_regression_compare.png"), fullPage: true });

    console.log("[4/7] Verifying GREEN HSRP & RED Negative Control on Detection Studio ...");
    await page.getByRole("button", { name: /Clear Image/i }).click();
    await page.locator('input[type="file"]').first().setInputFiles(SYN_HSRP_IMG);
    await page.getByRole("button", { name: /^DETECT NUMBER PLATE$/i }).click();
    await page.waitForSelector("text=MH12DE1433", { timeout: 30000 });
    await page.waitForSelector("text=GREEN · Plate detected & OCR reliable", { timeout: 10000 });

    await page.getByRole("button", { name: /Clear Image/i }).click();
    await page.locator('input[type="file"]').first().setInputFiles(SYN_NEG_IMG);
    await page.getByRole("button", { name: /^DETECT NUMBER PLATE$/i }).click();
    await page.waitForSelector("text=No Reliable Number Plate Localized", { timeout: 30000 });

    console.log("[5/7] Checking Processing Workspace ...");
    await page.getByRole("button", { name: /Processing Workspace/i }).click();
    await page.waitForSelector("text=Image Processing & CV Pipeline Workspace", { timeout: 10000 });

    console.log("[6/7] Testing Batch Processing multi-file upload & export controls ...");
    await page.getByRole("button", { name: /Batch Processing/i }).click();
    const batchInput = page.locator('input[type="file"]').first();
    await batchInput.setInputFiles([SYN_HSRP_IMG, SYN_NEG_IMG]);
    await page.getByRole("button", { name: /Process All Images/i }).click();
    const exportCsvBtn = page.getByRole("button", { name: /Export CSV/i });
    await exportCsvBtn.waitFor({ state: "visible", timeout: 45000 });
    const batchTableText = await page.locator("table").textContent();
    assert(batchTableText && batchTableText.includes("MH12DE1433"), "Batch table missing MH12DE1433 result");
    const exportJsonBtn = page.getByRole("button", { name: /Export JSON/i });
    assert(await exportJsonBtn.isVisible(), "Batch Export JSON button missing");

    console.log("[7/7] Verifying Analytics & Detection Comparison Dashboard & About page ...");
    await page.getByRole("button", { name: /Analytics & Evaluation/i }).click();
    await page.waitForSelector("text=Computer Vision Detection Comparison", { timeout: 15000 });
    await page.waitForSelector("text=OpenCV Contour Baseline", { timeout: 10000 });
    await page.waitForSelector("text=Fine-Tuned YOLO11n ONNX", { timeout: 10000 });
    await page.screenshot({ path: path.join(SHOT_DIR, "04_analytics_comparison.png"), fullPage: true });

    await page.getByRole("button", { name: /About Project/i }).click();
    await page.waitForSelector("text=keremberke/license-plate-object-detection", { timeout: 10000 });

    // Mobile responsive check (390px viewport)
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole("button", { name: /Open navigation/i }).click().catch(() => {});

    assert(consoleErrors.length === 0, `Browser console errors detected: ${consoleErrors.join(" | ")}`);
    assert(pageErrors.length === 0, `Uncaught page errors detected: ${pageErrors.join(" | ")}`);
    assert(httpErrors.length === 0, `HTTP >=500 errors detected: ${httpErrors.join(" | ")}`);

    console.log(JSON.stringify({
      status: "E2E_PASSED",
      target_url: BASE_URL,
      console_errors: 0,
      page_errors: 0,
      http_500_errors: 0,
      screenshots_dir: SHOT_DIR,
    }, null, 2));
  } finally {
    await browser.close();
  }
}

run().catch((err) => {
  console.error("E2E_FAILED:", err);
  process.exit(1);
});
