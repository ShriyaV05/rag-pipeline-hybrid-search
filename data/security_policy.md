# Nexora Technologies — Information Security Policy

**Document ID:** SEC-POL-2026-07  
**Effective Date:** March 1, 2026  
**Owner:** Information Security & Compliance Team  
**Compliance Alignment:** SOC 2 Type II, ISO/IEC 27001:2022, GDPR

## 1. Access Control and Authentication

Nexora enforces the **Principle of Least Privilege** across all production, staging, and corporate systems.

- **Single Sign-On (SSO):** All SaaS applications used for company data must integrate with Nexora Okta SSO using SAML 2.0 or OIDC.
- **Multi-Factor Authentication (MFA):** Phishing-resistant hardware security keys (**FIDO2/WebAuthn**, e.g., YubiKey 5) are **mandatory** for all engineering, DevOps, and finance personnel accessing AWS, GitHub, or customer databases. SMS-based OTP is explicitly prohibited for corporate accounts.
- **Session Timeouts:** Production admin consoles expire after **30 minutes** of inactivity; corporate web applications expire after **12 hours**.
- **Quarterly Access Reviews:** Managers and resource owners must review and recertify role-based access control (RBAC) group memberships every **90 days**. Stale permissions not re-approved within **14 days** of notice are automatically revoked.

### 1.1 Password Standards

For legacy or break-glass accounts that cannot use SSO:

- Minimum length: **16 characters** (random passphrase stored in 1Password Enterprise).
- Password rotation: Required every **90 days** for shared break-glass credentials, or immediately following suspected exposure.
- Passwords must never be shared over Slack, email, Jira tickets, or plain-text files.

## 2. Data Classification and Encryption

All company data must be assigned one of four classification levels.

| Level | Description | Example Data |
| --- | --- | --- |
| **Public** | Approved for external distribution | Marketing site, public API docs |
| **Internal** | Low-risk business operational data | Team wikis, meeting notes |
| **Confidential** | Restricted business or partner data | Contracts, pricing sheets, source code |
| **Restricted** | Regulated or high-impact secrets | Customer PII, payment tokens, API keys, KMS keys |

### 2.1 Encryption Requirements

- **Data at Rest:** All **Confidential** and **Restricted** data must be encrypted using **AES-256** (e.g., AWS KMS-managed keys with annual automatic rotation).
- **Data in Transit:** All external and inter-service traffic must enforce **TLS 1.3** (TLS 1.2 is permitted only for documented legacy partner integrations with VP Security exception). SSLv3, TLS 1.0, and TLS 1.1 are strictly disabled.
- **Database Credentials & Secrets:** Hardcoding secrets in Git repositories is prohibited. Secrets must be stored in **AWS Secrets Manager** or **HashiCorp Vault**, injected at runtime via IAM roles.

## 3. Endpoint and Device Security

- **Full-Disk Encryption:** FileVault (macOS) or BitLocker (Windows) must be enabled on 100% of company-issued laptops.
- **Screen Lock:** Automatic lock after **5 minutes** of inactivity.
- **Patch Management:** Critical OS and browser security patches (CVSS >= 9.0) must be installed within **48 hours** of release; high-severity patches (CVSS 7.0–8.9) within **14 days**.
- **USB & Removable Media:** Unencrypted USB storage devices are blocked via MDM policy. Exceptions require time-bound approval from `security-ops@nexoratech.example`.

## 4. Incident Response and Breach Notification

Security incidents are classified by severity to determine response SLAs.

### 4.1 Severity Levels and Response SLAs

- **SEV-1 (Critical):** Active data breach, ransomware, leaked production root credentials, or confirmed unauthorized access to customer PII.
  - Initial Triage SLA: **15 minutes** (24/7 paging via PagerDuty)
  - Executive Escalation: **30 minutes**
  - Customer/Regulatory Notification: Within **72 hours** for GDPR-scoped personal data breaches.
- **SEV-2 (High):** Suspected credential compromise, high-severity vulnerability actively exploitable in production, or unauthorized lateral movement.
  - Initial Triage SLA: **1 hour**
  - Containment Target: **4 hours**
- **SEV-3 (Medium):** Phishing attempt clicked with no confirmed exfiltration, lost encrypted laptop, or non-production misconfiguration.
  - Initial Triage SLA: **4 business hours**
- **SEV-4 (Low):** Policy deviation, spam wave, or minor configuration drift.
  - Initial Triage SLA: **2 business days**

### 4.2 Reporting Suspected Incidents

Employees must report suspected security incidents immediately through:
1. Slack command `/security-incident` (preferred for urgent events)
2. Email: `incident@nexoratech.example`
3. Emergency phone line (listed on the internal Confluence runbook)

Employees must **not** attempt to delete evidence, modify compromised logs, or confront a suspected malicious actor directly.

## 5. Data Retention and Disposal

- **Application & Audit Logs:** Retained in hot storage for **90 days** and immutable cold archive (S3 Glacier Object Lock) for **365 days** (7 years for financial audit trails).
- **Customer Data Upon Termination:** Deleted from primary databases within **30 days** of contract termination and purged from encrypted backups within **90 days**.
- **Decommissioned Hardware:** Devices are cryptographically wiped (NIST SP 800-88) and certified destroyed before recycling.

## 6. Third-Party Vendor Security

Before onboarding any SaaS vendor or sub-processor that accesses Confidential or Restricted data:

- Vendors must pass a Security Questionnaire and provide a current **SOC 2 Type II report** (or ISO 27001 certificate).
- Data Processing Agreements (DPAs) with Standard Contractual Clauses (SCCs) must be executed for EU/UK personal data transfers.
- Re-assessment occurs annually for Tier-1 critical vendors.
