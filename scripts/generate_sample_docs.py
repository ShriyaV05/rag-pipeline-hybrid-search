"""Deterministically generate sample DOCX and PDF documents for Nexora Technologies.

Outputs:
  - data/vendor_security_faq.docx
  - data/incident_playbook.pdf
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def generate_docx(output_path: Path) -> None:
    """Create a realistic Vendor Security FAQ in DOCX format."""
    from docx import Document

    doc = Document()
    doc.add_heading("Nexora Technologies — Vendor Security FAQ", level=1)
    doc.add_paragraph(
        "Document ID: VSF-2026-03 | Owner: Trust & Compliance | Last Reviewed: May 2026"
    )
    doc.add_paragraph(
        "This FAQ supports enterprise customers and procurement teams conducting vendor "
        "security assessments of the Nexora hybrid search and document platform."
    )

    doc.add_heading("1. Certifications and Compliance", level=2)
    doc.add_paragraph(
        "Nexora Technologies maintains independent SOC 2 Type II attestation audited annually "
        "by an accredited third-party assessor and aligns its Information Security Management "
        "System (ISMS) with ISO/IEC 27001:2022. Penetration testing is performed every "
        "6 months by an external CREST-certified security firm, and executive summary "
        "reports are available under NDA."
    )

    doc.add_heading("2. Data Residency and Encryption", level=2)
    doc.add_paragraph(
        "Customers may choose data residency in either AWS US-East (Virginia) or AWS EU-Central "
        "(Frankfurt). All customer documents, vector embeddings, and metadata are encrypted at "
        "rest with AES-256 using KMS-managed keys rotated every 365 days, and encrypted in "
        "transit using TLS 1.3."
    )

    doc.add_heading("3. Sub-Processors and Retention Summary", level=2)
    table = doc.add_table(rows=4, cols=3)
    headers = ["Sub-Processor", "Purpose", "Primary Region"]
    rows = [
        ["Amazon Web Services (AWS)", "Cloud hosting, KMS, encrypted storage", "US-East / EU-Central"],
        ["Okta Inc.", "Enterprise SSO (SAML 2.0 / OIDC)", "United States / EU"],
        ["PagerDuty Inc.", "24/7 security and reliability paging", "United States"],
    ]
    for col_idx, text in enumerate(headers):
        table.rows[0].cells[col_idx].text = text
    for row_idx, row_vals in enumerate(rows, start=1):
        for col_idx, text in enumerate(row_vals):
            table.rows[row_idx].cells[col_idx].text = text

    doc.add_heading("4. Enterprise Support and Security SLAs", level=2)
    bullets = [
        "Customer data deletion requests under GDPR Article 17 are completed within 30 calendar days from primary databases and purged from encrypted backups within 90 calendar days.",
        "Zero customer document content is used to train foundation models or shared across tenant namespaces.",
        "Security questionnaires are returned by the Trust team within 5 business days of submission via trust@nexoratech.example.",
    ]
    for item in bullets:
        doc.add_paragraph(item, style="List Bullet")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))


def generate_pdf(output_path: Path) -> None:
    """Create a realistic multi-page Incident Response Playbook in PDF format."""
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Page 1
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "NEXORA INCIDENT PLAYBOOK", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        6,
        "Document ID: OPS-IRP-2026-11\n"
        "Owner: Site Reliability & Security Operations\n"
        "This playbook defines the operational runbook for declaring, triaging, mitigating, "
        "and reviewing production outages and security incidents at Nexora Technologies.",
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "1. Incident Commander Roles", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        6,
        "Every SEV-1 or SEV-2 incident requires four named roles assigned within 10 minutes "
        "of declaration in the dedicated Slack war room (#inc-YYYYMMDD-slug):\n"
        "- Incident Commander (IC): Owns coordination, decision velocity, and escalation.\n"
        "- Operations Lead: Executes mitigation, canary rollbacks, and failover commands.\n"
        "- Communications Lead: Updates the public status page every 20 minutes during SEV-1.\n"
        "- Scribe: Captures timeline timestamps, root hypotheses, and action items.",
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "2. Recovery Objectives", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        6,
        "Tier 0 services (Authentication, Payments, Public API v2) must meet a Recovery Time "
        "Objective (RTO) of 30 minutes and a Recovery Point Objective (RPO) of 5 minutes. "
        "Tier 1 services (Search, Ingestion, Dashboards) have an RTO of 2 hours and an RPO "
        "of 15 minutes. Automated PostgreSQL WAL archiving runs continuously to cross-region S3.",
    )

    # Page 2
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "3. Escalation and Status Updates", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        6,
        "If a SEV-1 incident remains unresolved after 60 minutes, the Incident Commander must "
        "escalate to the VP of Engineering and Chief Information Security Officer (CISO). "
        "For confirmed customer PII exposure, Legal initiates GDPR regulatory notification "
        "within 72 hours of discovery. External status page advisories must avoid naming "
        "internal hostnames or unverified root causes.",
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "4. Post-Incident Review Process", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        6,
        "All SEV-1 and SEV-2 incidents require a blameless Post-Incident Review (PIR) document "
        "published within 5 business days of resolution. The PIR must include the exact outage "
        "duration, customer impact count, timeline, contributing factors, detection gaps, and "
        "prioritized remediation tickets with owners and due dates. P0 corrective actions must "
        "be completed within 14 calendar days and reviewed at the weekly reliability forum.",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))


def main() -> int:
    docx_path = DATA_DIR / "vendor_security_faq.docx"
    pdf_path = DATA_DIR / "incident_playbook.pdf"
    generate_docx(docx_path)
    generate_pdf(pdf_path)
    print(f"Generated: {docx_path}")
    print(f"Generated: {pdf_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
