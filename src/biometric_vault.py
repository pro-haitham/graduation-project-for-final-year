import os
import json
import base64
import hashlib
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes


class BiometricVault:
    """
    Day 23 Deliverable: ISO/IEC 24745 Biometric Template Encryption at Rest.
    - Encrypts 128-D SFace embeddings using AES-256-GCM with unique 96-bit nonces.
    - Binds user_id as Additional Authenticated Data (AAD) to prevent template-swapping attacks.
    - Supports master key persistence (data/keys/biometric_master.key) or passphrase KDF.
    """
    def __init__(
        self,
        vault_path: str = "data/enrolled_users/encrypted_templates.json",
        key_path: str = "data/keys/biometric_master.key"
    ) -> None:
        self.vault_path = vault_path
        self.key_path = key_path
        os.makedirs(os.path.dirname(self.vault_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.key_path), exist_ok=True)
        self._master_key = self._load_or_generate_key()

    def _load_or_generate_key(self) -> bytes:
        if os.path.exists(self.key_path):
            with open(self.key_path, "rb") as f:
                raw = f.read().strip()
                if len(raw) == 32:
                    return raw
        key = AESGCM.generate_key(bit_length=256)
        with open(self.key_path, "wb") as f:
            f.write(key)
        return key

    @staticmethod
    def derive_key_from_passphrase(passphrase: str, salt: bytes) -> bytes:
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=600_000,
        )
        return kdf.derive(passphrase.encode("utf-8"))

    def encrypt_embedding(self, user_id: str, embedding: np.ndarray) -> Dict[str, str]:
        vec = np.asarray(embedding, dtype=np.float32).flatten()
        plaintext = vec.tobytes()
        nonce = os.urandom(12)
        aad = f"user:{user_id}:sface128".encode("utf-8")

        aesgcm = AESGCM(self._master_key)
        ciphertext = aesgcm.encrypt(nonce, plaintext, aad)
        template_hash = hashlib.sha256(plaintext).hexdigest()[:16]

        return {
            "cipher": "AES-256-GCM",
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
            "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
            "aad": aad.decode("utf-8"),
            "dim": str(vec.shape[0]),
            "integrity_prefix": template_hash,
            "encrypted_at": datetime.now(timezone.utc).isoformat()
        }

    def decrypt_embedding(self, user_id: str, record: Dict[str, str]) -> np.ndarray:
        nonce = base64.b64decode(record["nonce_b64"])
        ciphertext = base64.b64decode(record["ciphertext_b64"])
        aad = f"user:{user_id}:sface128".encode("utf-8")

        aesgcm = AESGCM(self._master_key)
        plaintext = aesgcm.decrypt(nonce, ciphertext, aad)
        vec = np.frombuffer(plaintext, dtype=np.float32).copy()
        return vec

    def save_vault(self, templates: Dict[str, np.ndarray], roles: Optional[Dict[str, str]] = None) -> None:
        roles = roles or {}
        payload: Dict[str, Any] = {
            "schema_version": "1.0-ISO24745",
            "encryption": "AES-256-GCM",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "users": {}
        }
        for uid, emb in templates.items():
            payload["users"][uid] = {
                "role": roles.get(uid, "standard"),
                "encrypted_template": self.encrypt_embedding(uid, emb)
            }
        with open(self.vault_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def load_vault(self) -> tuple[Dict[str, np.ndarray], Dict[str, str]]:
        if not os.path.exists(self.vault_path):
            return {}, {}
        with open(self.vault_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        templates: Dict[str, np.ndarray] = {}
        roles: Dict[str, str] = {}
        for uid, entry in payload.get("users", {}).items():
            enc_rec = entry["encrypted_template"]
            templates[uid] = self.decrypt_embedding(uid, enc_rec)
            roles[uid] = entry.get("role", "standard")
        return templates, roles
