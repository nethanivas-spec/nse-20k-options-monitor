/**
 * Google Apps Script — 09:00 IST Daily Health Alert for nse-20k-options-monitor
 *
 * Checks BOTH:
 *   1. Today's GitHub Actions workflow run is active or succeeded (not failed/missing).
 *   2. Fresh encrypted data has been saved TODAY in `docs/encrypted_state.json`
 *      by verifying `updated_hint` (not only the run status!).
 *
 * Setup:
 *   - Paste into script.google.com -> New project
 *   - Set ALERT_EMAIL below to your own email address (or Script Properties key `ALERT_EMAIL`)
 *   - Add a Time-driven trigger: `checkEngineHealthAt0900IST` -> Day timer -> 08:45–09:15 IST
 *   - Run `testSendAlertEmail()` once to verify email delivery.
 */

var REPO_OWNER = "nethanivas-spec";
var REPO_NAME = "nse-20k-options-monitor";
var WORKFLOW_FILE = "indian_1k_mock_test.yml";
var STATE_URL = "https://raw.githubusercontent.com/" + REPO_OWNER + "/" + REPO_NAME + "/main/docs/encrypted_state.json";
var MAX_DATA_AGE_MINUTES = 15;

// Official NSE Weekday Holidays (keep in sync with src/nse_holidays.py)
var NSE_HOLIDAYS = {
  "2026-01-15": true, "2026-01-26": true, "2026-03-03": true, "2026-03-26": true,
  "2026-03-31": true, "2026-04-03": true, "2026-04-14": true, "2026-05-01": true,
  "2026-05-28": true, "2026-06-26": true, "2026-09-14": true, "2026-10-02": true,
  "2026-10-20": true, "2026-11-10": true, "2026-11-24": true, "2026-12-25": true,
  "2027-01-26": true, "2027-03-10": true, "2027-03-22": true, "2027-03-26": true,
  "2027-04-14": true, "2027-04-15": true, "2027-04-19": true, "2027-05-17": true,
  "2027-06-16": true, "2027-10-29": true
};

function getAlertEmail_() {
  var prop = PropertiesService.getScriptProperties().getProperty("ALERT_EMAIL");
  if (prop && prop.trim()) return prop.trim();
  return Session.getActiveUser().getEmail();
}

function getTodayIST_() {
  return Utilities.formatDate(new Date(), "Asia/Kolkata", "yyyy-MM-dd");
}

function isWeekendIST_() {
  var dow = Utilities.formatDate(new Date(), "Asia/Kolkata", "u"); // 1=Mon ... 7=Sun
  return dow === "6" || dow === "7";
}

function parseIstHint_(hintStr) {
  // Expected format: "2026-12-29 09:00:12 IST"
  if (!hintStr) return null;
  var clean = String(hintStr).replace(" IST", "").trim();
  var m = clean.match(/^(\d{4})-(\d{2})-(\d{2})\s+(\d{2}):(\d{2}):(\d{2})$/);
  if (!m) return null;
  var iso = m[1] + "-" + m[2] + "-" + m[3] + "T" + m[4] + ":" + m[5] + ":" + m[6] + "+05:30";
  var d = new Date(iso);
  return isNaN(d.getTime()) ? null : d;
}

function getGithubHeaders_() {
  var headers = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
  };
  var token = PropertiesService.getScriptProperties().getProperty("GH_ACTIONS_TOKEN");
  if (token && token.trim()) {
    headers["Authorization"] = "Bearer " + token.trim();
  }
  return headers;
}

function checkWorkflowStatus_(todayIst) {
  var url = "https://api.github.com/repos/" + REPO_OWNER + "/" + REPO_NAME +
    "/actions/workflows/" + WORKFLOW_FILE + "/runs?per_page=5";
  var resp = UrlFetchApp.fetch(url, {
    muteHttpExceptions: true,
    headers: getGithubHeaders_()
  });
  if (resp.getResponseCode() !== 200) {
    return { ok: false, reason: "GitHub API returned HTTP " + resp.getResponseCode() };
  }
  var data = JSON.parse(resp.getContentText());
  var runs = data.workflow_runs || [];
  var todayRuns = runs.filter(function(r) {
    var createdIst = Utilities.formatDate(new Date(r.created_at), "Asia/Kolkata", "yyyy-MM-dd");
    return createdIst === todayIst;
  });
  if (todayRuns.length === 0) {
    return { ok: false, reason: "No GitHub Actions run started today (" + todayIst + ")." };
  }

  // Evaluate ALL runs today so a waiting/queued backup run never hides an active or succeeded run.
  var activeRun = null;
  var succeededRun = null;
  var queuedRun = null;
  for (var i = 0; i < todayRuns.length; i++) {
    var r = todayRuns[i];
    if (r.status === "in_progress") {
      activeRun = r;
      break;
    }
    if (!succeededRun && r.status === "completed" && r.conclusion === "success") {
      succeededRun = r;
    }
    if (!queuedRun && (r.status === "queued" || r.status === "waiting")) {
      queuedRun = r;
    }
  }
  if (activeRun) {
    return { ok: true, status: activeRun.status, conclusion: activeRun.conclusion, url: activeRun.html_url };
  }
  if (succeededRun) {
    return { ok: true, status: succeededRun.status, conclusion: succeededRun.conclusion, url: succeededRun.html_url };
  }
  if (queuedRun) {
    return { ok: true, status: queuedRun.status, conclusion: queuedRun.conclusion, url: queuedRun.html_url };
  }

  var latest = todayRuns[0];
  return {
    ok: false,
    reason: "Latest run is status=" + latest.status + ", conclusion=" + latest.conclusion + " (" + latest.html_url + ")"
  };
}

function checkDataFreshness_(todayIst) {
  var resp = UrlFetchApp.fetch(STATE_URL + "?t=" + Date.now(), { muteHttpExceptions: true });
  if (resp.getResponseCode() !== 200) {
    return { ok: false, reason: "Could not fetch encrypted_state.json (HTTP " + resp.getResponseCode() + ")." };
  }
  var state = JSON.parse(resp.getContentText());
  var hint = state.updated_hint || "";
  var parsed = parseIstHint_(hint);
  if (!parsed) {
    return { ok: false, reason: "Missing or invalid updated_hint in encrypted_state.json: '" + hint + "'." };
  }
  var dataDate = Utilities.formatDate(parsed, "Asia/Kolkata", "yyyy-MM-dd");
  var ageMinutes = Math.round((Date.now() - parsed.getTime()) / 60000);
  if (dataDate !== todayIst) {
    return { ok: false, reason: "Data date is " + dataDate + ", not today (" + todayIst + "). Last hint: " + hint };
  }
  if (ageMinutes > MAX_DATA_AGE_MINUTES) {
    return { ok: false, reason: "Data is stale (" + ageMinutes + " min old > " + MAX_DATA_AGE_MINUTES + " min). Last hint: " + hint };
  }
  return { ok: true, hint: hint, ageMinutes: ageMinutes };
}

function checkEngineHealthAt0900IST() {
  var todayIst = getTodayIST_();
  if (isWeekendIST_() || NSE_HOLIDAYS[todayIst]) {
    Logger.log("Skipping alert check on weekend/NSE holiday: " + todayIst);
    return;
  }

  var runCheck = checkWorkflowStatus_(todayIst);
  var dataCheck = checkDataFreshness_(todayIst);

  if (runCheck.ok && dataCheck.ok) {
    Logger.log("OK (" + todayIst + "): Run " + runCheck.status + ", data age " + dataCheck.ageMinutes + "m (" + dataCheck.hint + ")");
    return;
  }

  var issues = [];
  if (!runCheck.ok) issues.push("RUN: " + runCheck.reason);
  if (!dataCheck.ok) issues.push("DATA: " + dataCheck.reason);

  var subject = "[ALERT] NSE Paper Engine Issue — " + todayIst;
  var body = "The 09:00 IST health check detected an issue:\n\n" +
    issues.join("\n") + "\n\n" +
    "Repo: https://github.com/" + REPO_OWNER + "/" + REPO_NAME + "/actions\n";

  var email = getAlertEmail_();
  MailApp.sendEmail(email, subject, body);
  Logger.log("Alert email sent to " + email + ": " + issues.join(" | "));
}

function triggerMorningSession_() {
  var todayIst = getTodayIST_();
  if (isWeekendIST_() || NSE_HOLIDAYS[todayIst]) {
    Logger.log("Skipping morning dispatch on weekend/NSE holiday: " + todayIst);
    return { dispatched: false, reason: "holiday_or_weekend" };
  }

  // Check if a run is already active, queued, or waiting today to avoid duplicates
  var runsUrl = "https://api.github.com/repos/" + REPO_OWNER + "/" + REPO_NAME +
    "/actions/workflows/" + WORKFLOW_FILE + "/runs?per_page=5";
  var runsResp = UrlFetchApp.fetch(runsUrl, {
    muteHttpExceptions: true,
    headers: getGithubHeaders_()
  });
  if (runsResp.getResponseCode() === 200) {
    var runsData = JSON.parse(runsResp.getContentText());
    var runs = runsData.workflow_runs || [];
    for (var i = 0; i < runs.length; i++) {
      var r = runs[i];
      var createdIst = Utilities.formatDate(new Date(r.created_at), "Asia/Kolkata", "yyyy-MM-dd");
      if (createdIst === todayIst && (r.status === "in_progress" || r.status === "queued" || r.status === "waiting")) {
        Logger.log("Skipping morning dispatch: run already " + r.status + " today (" + todayIst + ").");
        return { dispatched: false, reason: "already_active_or_queued", status: r.status };
      }
    }
  } else {
    Logger.log("WARN: Could not verify existing runs (HTTP " + runsResp.getResponseCode() + "); proceeding carefully.");
  }

  var token = PropertiesService.getScriptProperties().getProperty("GH_ACTIONS_TOKEN");
  if (!token || !token.trim()) {
    Logger.log("ERROR: Script Property GH_ACTIONS_TOKEN is not set; skipping dispatch.");
    return { dispatched: false, reason: "missing_token" };
  }

  var dispatchUrl = "https://api.github.com/repos/" + REPO_OWNER + "/" + REPO_NAME +
    "/actions/workflows/" + WORKFLOW_FILE + "/dispatches";
  var payload = JSON.stringify({ ref: "main", inputs: { mode: "session" } });
  var resp = UrlFetchApp.fetch(dispatchUrl, {
    method: "post",
    contentType: "application/json",
    muteHttpExceptions: true,
    headers: {
      "Accept": "application/vnd.github+json",
      "Authorization": "Bearer " + token.trim(),
      "X-GitHub-Api-Version": "2022-11-28"
    },
    payload: payload
  });
  var code = resp.getResponseCode();
  Logger.log("Morning dispatch response HTTP " + code + " (" + todayIst + ")");
  return { dispatched: code === 204, statusCode: code };
}

// Public wrapper for Google Apps Script Time-driven Trigger dropdown (functions ending in _ are hidden)
function triggerMorningSession() {
  return triggerMorningSession_();
}

function testSendAlertEmail() {
  var email = getAlertEmail_();
  MailApp.sendEmail(
    email,
    "[TEST] NSE Paper Engine Alert Check",
    "This is a test email from Google Apps Script. If you received this, your 09:00 IST alert email works."
  );
  Logger.log("Test email sent to " + email);
}
