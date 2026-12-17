import os
import re
import json
import hmac
import base64
import hashlib
from datetime import datetime, timezone
from typing import Dict, Any, Tuple, Optional
from src.recognition_engine import RecognitionEngine
from src.security_audit import SecurityAuditManager


class RBACManager:
    """
    Day 25 Deliverable: Role-Based Access Control (RBAC) & Privileged Action Auditing.
    - Enforces 'admin' vs 'standard' roles for enrollment, deletion, and threshold tuning.
    - Stores fallback admin passphrase as PBKDF2-HMAC-SHA256 (600k iterations, random 16-byte salt).
    - Records all administrative actions into the tamper-evident SHA-256 audit ledger.
    """
    VALID_ROLES = ("admin", "standard")
    USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_\-]{2,32}$")
    PBKDF2_ITERATIONS = 600_000

    def __init__(
        self,
        engine: RecognitionEngine,
        audit: SecurityAuditManager,
        cred_path: str = "data/keys/admin_auth.json"
    ) -> None:
        self.engine = engine
        self.audit = audit
        self.cred_path = cred_path
        os.makedirs(os.path.dirname(self.cred_path), exist_ok=True)

    @classmethod
    def _hash_passphrase(cls, passphrase: str, salt: bytes) -> bytes:
        return hashlib.pbkdf2_hmac(
            "sha256",
            passphrase.encode("utf-8"),
            salt,
            cls.PBKDF2_ITERATIONS,
            dklen=32
        )

    def has_admin_passphrase(self) -> bool:
        return os.path.exists(self.cred_path)

    def set_admin_passphrase(self, passphrase: str) -> None:
        if len(passphrase) < 8:
            raise ValueError("Admin passphrase must be at least 8 characters.")
        salt = os.urandom(16)
        digest = self._hash_passphrase(passphrase, salt)
        payload = {
            "kdf": "PBKDF2-HMAC-SHA256",
            "iterations": self.PBKDF2_ITERATIONS,
            "salt_b64": base64.b64encode(salt).decode("ascii"),
            "hash_b64": base64.b64encode(digest).decode("ascii"),
            "updated_at": datetime.now(timezone.utc).isoformat()
        }
        with open(self.cred_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        self.audit.log_event("ADMIN_CRED_SET", "SYSTEM", "GRANTED", details={"kdf": "PBKDF2-HMAC-SHA256"})

    def verify_admin_passphrase(self, passphrase: str) -> bool:
        if not self.has_admin_passphrase():
            return False
        with open(self.cred_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        salt = base64.b64decode(data["salt_b64"])
        expected = base64.b64decode(data["hash_b64"])
        candidate = self._hash_passphrase(passphrase, salt)
        ok = hmac.compare_digest(candidate, expected)
        self.audit.log_event(
            "ADMIN_PASSPHRASE_AUTH",
            "ADMIN_FALLBACK",
            "GRANTED" if ok else "DENIED",
            details={"method": "pbkdf2"}
        )
        return ok

    def is_admin(self, actor_id: str) -> bool:
        return self.engine.get_user_role(actor_id) == "admin"

    def authorize_admin_action(
        self,
        actor_id: Optional[str] = None,
        passphrase: Optional[str] = None
    ) -> Tuple[bool, str]:
        if actor_id and self.is_admin(actor_id):
            return True, f"Authorized via biometric admin role ({actor_id})"
        if passphrase and self.verify_admin_passphrase(passphrase):
            return True, "Authorized via admin passphrase"
        self.audit.log_event(
            "RBAC_DENIED",
            actor_id or "ANONYMOUS",
            "DENIED",
            details={"reason": "Insufficient privileges"}
        )
        return False, "Access denied: Admin privileges required."

    def change_user_role(
        self,
        actor_id: str,
        target_user_id: str,
        new_role: str
    ) -> Tuple[bool, str]:
        if not self.is_admin(actor_id):
            self.audit.log_event("ROLE_CHANGE", actor_id, "DENIED", details={"target": target_user_id})
            return False, "Denied: Only admins can change user roles."
        if new_role not in self.VALID_ROLES:
            return False, f"Invalid role '{new_role}'. Must be one of {self.VALID_ROLES}."
        if target_user_id not in self.engine.enrolled_templates:
            return False, f"User '{target_user_id}' not found."

        # Prevent locking out the last remaining admin
        if self.engine.get_user_role(target_user_id) == "admin" and new_role != "admin":
            admin_count = sum(1 for r in self.engine.user_roles.values() if r == "admin")
            if admin_count <= 1:
                return False, "Denied: Cannot demote the last remaining admin."

        self.engine.set_user_role(target_user_id, new_role)
        self.audit.log_event(
            "ROLE_CHANGE",
            actor_id,
            "GRANTED",
            details={"target": target_user_id, "new_role": new_role}
        )
        return True, f"Updated '{target_user_id}' role to '{new_role}'."

    def delete_user_as_admin(self, actor_id: str, target_user_id: str) -> Tuple[bool, str]:
        if not self.is_admin(actor_id):
            self.audit.log_event("USER_DELETE", actor_id, "DENIED", details={"target": target_user_id})
            return False, "Denied: Only admins can delete users."
        if target_user_id == actor_id:
            return False, "Denied: Admin cannot delete their own active account."
        if target_user_id not in self.engine.enrolled_templates:
            return False, f"User '{target_user_id}' not found."

        self.engine.delete_user(target_user_id)
        self.audit.log_event("USER_DELETE", actor_id, "GRANTED", details={"target": target_user_id})
        return True, f"Deleted user '{target_user_id}' from encrypted vault."

    def update_similarity_threshold(self, actor_id: str, new_threshold: float) -> Tuple[bool, str]:
        if not self.is_admin(actor_id):
            self.audit.log_event("THRESHOLD_UPDATE", actor_id, "DENIED", details={"requested": new_threshold})
            return False, "Denied: Only admins can tune recognition thresholds."
        if not (0.20 <= new_threshold <= 0.85):
            return False, "Invalid threshold: must be between 0.20 and 0.85."

        old_t = self.engine.similarity_threshold
        self.engine.similarity_threshold = float(new_threshold)
        self.audit.log_event(
            "THRESHOLD_UPDATE",
            actor_id,
            "GRANTED",
            details={"old": old_t, "new": new_threshold}
        )
        return True, f"Similarity threshold updated from {old_t:.2f} to {new_threshold:.2f}."

    def list_users_summary(self) -> Dict[str, Any]:
        return {
            "total_users": len(self.engine.enrolled_templates),
            "similarity_threshold": self.engine.similarity_threshold,
            "users": {uid: self.engine.get_user_role(uid) for uid in self.engine.enrolled_templates}
        }
