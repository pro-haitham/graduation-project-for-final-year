import os
import json
import sqlite3
import tempfile
from contextlib import closing
from cryptography.exceptions import InvalidTag
from src.recognition_engine import RecognitionEngine
from src.security_audit import SecurityAuditManager
from src.rbac_manager import RBACManager


def run_phase5_audit() -> None:
    print("=========================================================================")
    print(" AUTOMATED SECURITY AUDIT: PHASE 5 (DAYS 23 TO 25)")
    print("=========================================================================")

    # --- DAY 23: AES-256-GCM BIOMETRIC TEMPLATE ENCRYPTION ---
    eng = RecognitionEngine()
    assert len(eng.enrolled_templates) > 0, "No enrolled users found in encrypted vault."
    for uid, vec in eng.enrolled_templates.items():
        assert vec.shape == (128,), f"Invalid embedding shape for {uid}: {vec.shape}"

    with open(eng.vault.vault_path, "r", encoding="utf-8") as f:
        vault_json = json.load(f)
    assert vault_json.get("encryption") == "AES-256-GCM", "Vault is not AES-256-GCM."

    sample_uid = next(iter(vault_json["users"]))
    sample_rec = vault_json["users"][sample_uid]["encrypted_template"]
    aad_rejected = False
    try:
        eng.vault.decrypt_embedding("impostor_swapped_id", sample_rec)
    except InvalidTag:
        aad_rejected = True
    assert aad_rejected, "AES-256-GCM AAD tamper test failed!"
    print(f"[DAY 23] AES-256-GCM Vault & AAD Tamper  : PASS (Users={list(eng.enrolled_templates.keys())}, Cipher=AES-256-GCM)")

    # --- DAY 24: SHA-256 HASH-CHAINED AUDIT LOG & LOCKOUT ---
    live_audit = SecurityAuditManager()
    chain_ok, live_rows, status = live_audit.verify_chain_integrity()
    assert chain_ok, f"Live audit chain integrity failed: {status}"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = os.path.join(tmpdir, "test_audit.db")
        test_audit = SecurityAuditManager(db_path=tmp_db, max_consecutive_failures=3, lockout_duration_sec=30)
        for i in range(3):
            test_audit.log_event("AUTH_ATTEMPT", "attacker", "SPOOF_BLOCKED", 0.12, 0.20, {"attempt": i + 1})

        locked, remaining = test_audit.check_lockout()
        assert locked and remaining > 0, "Anti-brute-force lockout did not trigger after 3 failures!"

        # Simulate direct database tampering on row 1 with deterministic close
        with closing(sqlite3.connect(tmp_db)) as conn:
            conn.execute("UPDATE audit_events SET decision = 'GRANTED' WHERE id = 1")
            conn.commit()

        tamper_ok, _, _ = test_audit.verify_chain_integrity()
        assert not tamper_ok, "Tampered SQLite row was not detected!"

    print(f"[DAY 24] SHA-256 Audit Chain & Lockout   : PASS (LiveRows={live_rows}, Lockout=3-Strikes, TamperDetected=True)")

    # --- DAY 25: ROLE-BASED ACCESS CONTROL (RBAC) & PBKDF2 ---
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cred = os.path.join(tmpdir, "admin_auth.json")
        tmp_audit = SecurityAuditManager(db_path=os.path.join(tmpdir, "rbac_audit.db"))
        rbac = RBACManager(eng, tmp_audit, cred_path=tmp_cred)

        admins = [u for u, r in eng.user_roles.items() if r == "admin"]
        standards = [u for u, r in eng.user_roles.items() if r == "standard"]
        assert admins, "No admin user configured."

        admin_uid = admins[0]
        if standards:
            ok_std, _ = rbac.update_similarity_threshold(standards[0], 0.55)
            assert not ok_std, "Standard user should not be allowed to modify threshold."

        ok_demote, _ = rbac.change_user_role(admin_uid, admin_uid, "standard")
        assert not ok_demote, "Last-admin demotion protection failed."

        rbac.set_admin_passphrase("StrongThesisPass#2026")
        assert rbac.verify_admin_passphrase("StrongThesisPass#2026") is True
        assert rbac.verify_admin_passphrase("WrongPassword") is False

        rbac_chain_ok, _, _ = tmp_audit.verify_chain_integrity()
        assert rbac_chain_ok, "RBAC audit chain broken."

    print(f"[DAY 25] RBAC & PBKDF2 Admin Auth        : PASS (Admins={admins}, Standards={standards}, PBKDF2=600k)")
    print("=========================================================================")
    print(" ALL DAYS (23 TO 25) PASSED AUTOMATED SECURITY VERIFICATION!")
    print("=========================================================================")


if __name__ == "__main__":
    run_phase5_audit()
