# Google Cloud Scheduler & Apps Script Setup (No Secrets in Repo)

## Cost Notice
- **Google Cloud Scheduler:** Free tier includes **3 jobs/month free** (1 job = **$0/month**). Google Cloud requires a billing account attached to the project before enabling the Cloud Scheduler API.
- **Google Apps Script:** **$0/month** (free with your Google account).
- **GitHub Actions (public repo):** **$0/month** (unlimited standard runner minutes on public repositories).

---

## Option 1: Google Cloud Scheduler Console (Easy UI)
1. Open **Google Cloud Console** -> select or create a project -> make sure billing is linked (1 Scheduler job stays in the free tier: $0/month).
2. Enable the **Cloud Scheduler API**.
3. Go to **Cloud Scheduler -> Create job**:
   - **Name:** `nse-paper-engine-start`
   - **Region:** `asia-south1` (Mumbai)
   - **Frequency:** `35 8 * * 1-5`
   - **Timezone:** `India Standard Time (Asia/Kolkata)`
   - **Target type:** `HTTP`
   - **URL:** `https://api.github.com/repos/nethanivas-spec/nse-20k-options-monitor/actions/workflows/indian_1k_mock_test.yml/dispatches`
   - **HTTP method:** `POST`
   - **HTTP headers:**
     - `Accept`: `application/vnd.github+json`
     - `Authorization`: `Bearer <YOUR_FINE_GRAINED_GITHUB_PAT>`
     - `X-GitHub-Api-Version`: `2022-11-28`
     - `Content-Type`: `application/json`
   - **Body:** `{"ref":"main","inputs":{"mode":"session"}}`
4. Click **Create**, then click **Force run** once after review to test.

## Option 2: `gcloud` CLI Equivalent
```bash
gcloud scheduler jobs create http nse-paper-engine-start \
  --location=asia-south1 \
  --schedule="35 8 * * 1-5" \
  --time-zone="Asia/Kolkata" \
  --uri="https://api.github.com/repos/nethanivas-spec/nse-20k-options-monitor/actions/workflows/indian_1k_mock_test.yml/dispatches" \
  --http-method=POST \
  --headers="Accept=application/vnd.github+json,X-GitHub-Api-Version=2022-11-28,Content-Type=application/json,Authorization=Bearer <YOUR_FINE_GRAINED_GITHUB_PAT>" \
  --message-body='{"ref":"main","inputs":{"mode":"session"}}'
```
*(Never paste your real token into git, chat, or any file in this repo.)*

## Fine-Grained GitHub Token Scope
- Repository access: **Only select repositories** -> `nethanivas-spec/nse-20k-options-monitor`
- Repository permissions: **Actions: Read and write** (nothing else needed)
- Store it **only** inside Cloud Scheduler's `Authorization` header.

## What About the Old GitHub Cron?
- Kept as a **10-minute offset backup** (`15 3 * * 1-5` = `08:45 IST`) in `.github/workflows/indian_1k_mock_test.yml`.
- **Two sessions cannot trade at the same time** because:
  1. `concurrency.group: nse-20k-options-mock-trader-v2` with `cancel-in-progress: false` prevents parallel runs.
  2. `daily_scorecard[today]["session_completed"] == True` causes any second trigger on the same day to exit immediately after the first finishes.
