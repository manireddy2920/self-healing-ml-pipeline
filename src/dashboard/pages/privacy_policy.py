"""
Watchman — Privacy Policy page.
Rendered as a standalone Streamlit page (pages/ multipage pattern).
"""
import streamlit as st

st.set_page_config(
    page_title="Privacy Policy — Watchman",
    page_icon="🔒",
    layout="wide",
)

st.title("🔒 Privacy Policy")
st.caption("Last updated: December 2026")

st.markdown("""
## 1. Introduction

**Watchman** ("we", "our", or "the platform") is a self-healing ML pipeline monitoring
dashboard operated for internal use. This Privacy Policy explains what data we collect,
why we collect it, and how we protect it.

---

## 2. Data We Collect

| Category | Examples | Purpose |
|---|---|---|
| Authentication data | Username, hashed password | Identify and authorise users |
| Session data | JWT token (stored in browser session only) | Maintain your login session |
| Operational logs | Drift events, retraining jobs, model promotions | Pipeline audit trail |
| Usage metadata | Timestamps of API calls, actor username | Immutable audit log |

We do **not** collect personal financial data, credit card numbers, or any end-user
transaction data. All model inputs used for drift detection are aggregated statistical
features, not individual records.

---

## 3. How We Use Your Data

- **Authentication** — your credentials are used solely to verify your identity.
  Passwords are stored as bcrypt hashes and are never recoverable or logged in plaintext.
- **Audit logging** — every pipeline action (drift detection, retraining, model promotion,
  manual overrides) is recorded in an append-only audit log tied to your username.
  This log cannot be modified or deleted.
- **Analytics** — if Google Analytics is enabled by the administrator, anonymised page-view
  data is sent to Google. No personally identifiable information (PII) is included.
  You can opt out via the cookie consent banner on the login page.

---

## 4. Data Retention

| Data type | Retention |
|---|---|
| Audit log entries | Indefinite (append-only, deletion not supported) |
| Drift event records | Indefinite |
| Retraining job records | Indefinite |
| Session tokens (JWT) | Expire after 8 hours; not stored server-side |

---

## 5. Data Sharing

We do not sell, rent, or share your data with third parties, except:
- **MLflow** — model metadata (run IDs, metrics, artifact paths) is stored in the
  MLflow tracking server within the same infrastructure.
- **Google Analytics** — if enabled, anonymised usage data is shared with Google
  under their [Privacy Policy](https://policies.google.com/privacy).

---

## 6. Security

- All passwords are hashed with bcrypt (cost factor 12).
- API communication uses JWT (HS256) with a configurable expiry.
- When deployed with the included Nginx configuration, all traffic is encrypted
  with HTTPS/TLS. HTTP requests are automatically redirected to HTTPS.
- The PostgreSQL database is not exposed publicly — it is only accessible within
  the Docker network.

---

## 7. Your Rights

If this platform is used within a jurisdiction covered by GDPR or similar legislation,
you have the right to:
- Request a copy of data associated with your account.
- Request deletion of your user account (contact your system administrator).
- Withdraw consent for analytics at any time via the cookie banner.

---

## 8. Contact

For any privacy-related questions, contact your system administrator or the team
responsible for this deployment.

---

## 9. Changes to This Policy

We may update this policy as the platform evolves. The "Last updated" date at the top
of this page will reflect any changes.
""")

st.divider()
if st.button("← Back to Dashboard"):
    st.switch_page("app.py")
