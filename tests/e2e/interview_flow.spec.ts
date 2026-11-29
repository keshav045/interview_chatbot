import { mkdir, readFile } from "node:fs/promises";
import path from "node:path";
import { expect, test } from "../../apps/web/node_modules/@playwright/test";

const repoRoot =
  path.basename(process.cwd()) === "web"
    ? path.resolve(process.cwd(), "../..")
    : process.cwd();
const sampleResumePdf = path.resolve(repoRoot, "evals/resume_eval/samples/01_genai_standard.pdf");
const screenshotDir = path.resolve(repoRoot, "docs/screenshots");

async function maybeCapture(page: import("@playwright/test").Page, filename: string) {
  if (process.env.CAPTURE_SCREENSHOTS === "1") {
    await mkdir(screenshotDir, { recursive: true });
    await page.screenshot({ path: path.join(screenshotDir, filename), fullPage: true });
  }
}

const SUBSTANTIVE_ANSWER =
  "We selected pgvector with HNSW indexing over a standalone vector database because relational " +
  "tenant filters ran inside the same ACID transaction, which lowered p95 latency to 45ms and " +
  "simplified failover recovery in production benchmarks.";

async function completeInterviewQuestions(page: import("@playwright/test").Page) {
  for (let step = 0; step < 8; step++) {
    if (page.url().includes("/processing/") || page.url().includes("/report/")) {
      break;
    }
    const textarea = page.locator("#answer-textarea");
    await expect(textarea).toBeVisible();
    await textarea.fill(SUBSTANTIVE_ANSWER);
    await page.getByRole("button", { name: "Submit Answer" }).click();
    await page.waitForTimeout(250);
  }
  await expect(page).toHaveURL(/\/report\/.+/, { timeout: 30_000 });
}

test("desktop end-to-end: upload resume, 3-question interview, view report, download PDF", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("/");

  await expect(page.getByRole("heading", { name: /Practice technical and voice interviews/i })).toBeVisible();
  await maybeCapture(page, "desktop_landing.png");
  await page.getByRole("button", { name: "Continue as Guest" }).click();

  await expect(page).toHaveURL(/\/new$/);

  await page.setInputFiles("#resume-file-input", sampleResumePdf);
  await expect(page.locator("#profile-skills")).toBeVisible();
  const existingSkills = await page.locator("#profile-skills").inputValue();
  await page.locator("#profile-skills").fill(`${existingSkills}, Redis`);
  await page.getByRole("button", { name: "Save Profile Edits" }).click();
  await expect(page.getByText("Profile changes saved.")).toBeVisible();

  await page.locator("#question-count").fill("3");
  await page.getByRole("button", { name: "Start Interview" }).click();
  await expect(page).toHaveURL(/\/interview\/.+/);

  await completeInterviewQuestions(page);

  await expect(page.getByRole("heading", { name: /Evaluation Report/i })).toBeVisible();
  await expect(page.getByText("Practice feedback only. Not a hiring decision.")).toBeVisible();
  await expect(page.locator("svg.recharts-surface").first()).toBeVisible();
  await expect(page.getByText("Verbatim Evidence Quotes:")).toBeVisible();
  await expect(page.getByRole("heading", { name: "7-Day Action Plan" })).toBeVisible();
  await maybeCapture(page, "desktop_report.png");

  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download PDF" }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toMatch(/^interviewx_report_.*\.pdf$/);
  const downloadedPath = await download.path();
  expect(downloadedPath).toBeTruthy();
  if (downloadedPath) {
    const pdfBytes = await readFile(downloadedPath);
    expect(pdfBytes.subarray(0, 5).toString("utf-8")).toBe("%PDF-");
  }

  await page.getByRole("link", { name: "History" }).click();
  await expect(page).toHaveURL(/\/history$/);
  await expect(page.getByText("genai_engineer").first()).toBeVisible();

  await page.getByRole("link", { name: "Settings & Privacy" }).click();
  await expect(page).toHaveURL(/\/settings$/);
  await expect(page.getByRole("heading", { name: "Data Retention and Provider Policy" })).toBeVisible();
});

test("mobile phone viewport: upload and complete 3-question interview without horizontal overflow", async ({
  page,
}) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("/");

  await page.getByRole("button", { name: "Continue as Guest" }).click();
  await expect(page).toHaveURL(/\/new$/);

  const hasOverflowNew = await page.evaluate(
    () => document.documentElement.scrollWidth > window.innerWidth + 1
  );
  expect(hasOverflowNew).toBe(false);

  await page.setInputFiles("#resume-file-input", sampleResumePdf);
  await expect(page.locator("#profile-skills")).toBeVisible();
  await page.locator("#question-count").fill("3");
  await page.getByRole("button", { name: "Start Interview" }).click();

  await expect(page).toHaveURL(/\/interview\/.+/);
  const hasOverflowRoom = await page.evaluate(
    () => document.documentElement.scrollWidth > window.innerWidth + 1
  );
  expect(hasOverflowRoom).toBe(false);

  await completeInterviewQuestions(page);
  await expect(page.getByRole("heading", { name: /Evaluation Report/i })).toBeVisible();
  await maybeCapture(page, "mobile_report.png");
});
