"""
Watchman — Terms and Conditions page.
Rendered as a standalone Streamlit page (pages/ multipage pattern).
"""
import streamlit as st

st.set_page_config(
    page_title="Terms & Conditions — Watchman",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Terms & Conditions")
st.caption("Last updated: December 2026")

st.markdown("""
## 1. Acceptance of Terms

By accessing or using **Watchman** (the "Platform"), you agree to be bound by these
Terms and Conditions. If you do not agree, do not use the Platform.

---

## 2. Description of Service

Watchman is an internal MLOps monitoring dashboard that provides:
- Real-time data drift detection for ML models.
- Automated and manual retraining job management.
- Model validation, promotion, and rollback controls.
- An immutable audit trail of all pipeline actions.

Access is restricted to authorised users with valid credentials issued by an administrator.

---

## 3. User Accounts and Access Control

3.1 **Account creation** is restricted to administrators. You may not create an account
without explicit administrator approval.

3.2 **Role-based access** is enforced. Your account is assigned one of three roles:
- **viewer** — read-only access to drift events, retraining history, and model status.
- **ml_engineer** — viewer access plus the ability to trigger manual retraining.
- **admin** — full access including user management, model rollback, and audit log.

3.3 You are responsible for keeping your credentials confidential. Report any suspected
unauthorised access to your system administrator immediately.

3.4 Accounts may be disabled by an administrator at any time without prior notice.

---

## 4. Acceptable Use

You agree **not** to:
- Attempt to bypass authentication or authorisation controls.
- Use the Platform to access, modify, or delete data beyond the permissions of your role.
- Attempt to reverse-engineer, decompile, or extract model artifacts without authorisation.
- Use automated scripts or bots to interact with the API in a manner that disrupts service.
- Share your credentials with any other person.

---

## 5. Data and Model Artifacts

5.1 All model artifacts, training data, drift event records, and audit logs stored on the
Platform are the property of the organisation operating this deployment.

5.2 You may not export, copy, or redistribute model artifacts or audit data outside of
the Platform without explicit written permission from the system administrator.

5.3 The audit log is **append-only and immutable**. Actions you take on the Platform
(retraining triggers, model rollbacks, manual overrides) are permanently recorded with
your username and cannot be deleted.

---

## 6. Availability and Reliability

The Platform is provided on an "as is" basis. We make no guarantees regarding:
- Uptime or availability.
- Accuracy of drift detection results.
- Suitability of automatically promoted models for any specific production use case.

You are responsible for validating model behaviour in your specific domain before
acting on Platform recommendations in critical systems.

---

## 7. Limitation of Liability

To the maximum extent permitted by applicable law, the operators of this Platform are
not liable for any direct, indirect, incidental, or consequential damages arising from
your use of the Platform, including but not limited to:
- Incorrect model promotions or rollbacks.
- Data loss due to infrastructure failure.
- Decisions made based on drift detection results.

---

## 8. Modifications

We reserve the right to modify these Terms at any time. Continued use of the Platform
after changes are posted constitutes acceptance of the revised Terms.

---

## 9. Governing Law

These Terms are governed by the laws of the jurisdiction in which the operating
organisation is incorporated, without regard to conflict of law principles.

---

## 10. Contact

Questions about these Terms should be directed to your system administrator.
""")

st.divider()
if st.button("← Back to Dashboard"):
    st.switch_page("app.py")
