import os
import json
import glob
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
from src.biometric_vault import BiometricVault


class RecognitionEngine:
    """
    SFace Biometric Identity Engine backed by AES-256-GCM Encrypted Template Vault (Day 23).
    """
    def __init__(
        self,
        model_path: str = "models/face_recognition_sface_2021dec.onnx",
        db_dir: str = "data/enrolled_users",
        similarity_threshold: float = 0.42
    ) -> None:
        self.model_path = model_path
        self.db_dir = db_dir
        self.similarity_threshold = similarity_threshold
        os.makedirs(self.db_dir, exist_ok=True)

        self.recognizer = cv2.FaceRecognizerSF.create(self.model_path, "")
        self.vault = BiometricVault(
            vault_path=os.path.join(self.db_dir, "encrypted_templates.json"),
            key_path="data/keys/biometric_master.key"
        )
        self.enrolled_templates: Dict[str, np.ndarray] = {}
        self.user_roles: Dict[str, str] = {}
        self._load_and_migrate_templates()

    def _load_and_migrate_templates(self) -> None:
        # 1. Load already-encrypted templates from AES-256-GCM vault
        self.enrolled_templates, self.user_roles = self.vault.load_vault()

        # 2. Migrate any legacy plaintext .npy / .json templates into encrypted vault & remove plaintext
        migrated = False
        for npy_file in glob.glob(os.path.join(self.db_dir, "*.npy")):
            uid = os.path.splitext(os.path.basename(npy_file))[0]
            emb = np.load(npy_file).astype(np.float32).flatten()
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
            self.enrolled_templates[uid] = emb
            self.user_roles.setdefault(uid, "admin" if len(self.enrolled_templates) == 1 else "standard")
            os.remove(npy_file)
            migrated = True

        legacy_json = os.path.join(self.db_dir, "templates.json")
        if os.path.exists(legacy_json):
            with open(legacy_json, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
            for uid, vec_list in raw_data.items():
                emb = np.array(vec_list, dtype=np.float32).flatten()
                norm = np.linalg.norm(emb)
                if norm > 0:
                    emb = emb / norm
                self.enrolled_templates[uid] = emb
                self.user_roles.setdefault(uid, "admin" if len(self.enrolled_templates) == 1 else "standard")
            os.remove(legacy_json)
            migrated = True

        if migrated:
            self.vault.save_vault(self.enrolled_templates, self.user_roles)

    def extract_embedding(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(frame, face_row)
        feat = self.recognizer.feature(aligned)
        vec = feat.flatten().astype(np.float32)
        norm = np.linalg.norm(vec)
        return (vec / norm) if norm > 0 else vec

    def enroll_user(self, user_id: str, embeddings: List[np.ndarray], role: str = "standard") -> bool:
        if not embeddings:
            return False
        stacked = np.vstack(embeddings)
        mean_vec = np.mean(stacked, axis=0).astype(np.float32)
        norm = np.linalg.norm(mean_vec)
        if norm == 0:
            return False
        mean_vec /= norm

        self.enrolled_templates[user_id] = mean_vec
        if not self.user_roles:
            self.user_roles[user_id] = "admin"
        else:
            self.user_roles[user_id] = role
        self.vault.save_vault(self.enrolled_templates, self.user_roles)
        return True

    def verify_identity(self, probe_embedding: np.ndarray) -> Tuple[bool, str, float]:
        if not self.enrolled_templates:
            return False, "Unknown", 0.0

        best_user = "Unknown"
        best_score = -1.0
        for uid, stored_emb in self.enrolled_templates.items():
            score = float(np.dot(probe_embedding, stored_emb))
            if score > best_score:
                best_score = score
                best_user = uid

        is_match = best_score >= self.similarity_threshold
        return is_match, (best_user if is_match else "Unknown"), best_score

    def get_user_role(self, user_id: str) -> str:
        return self.user_roles.get(user_id, "standard")

    def set_user_role(self, user_id: str, role: str) -> bool:
        if user_id not in self.enrolled_templates or role not in ("admin", "standard"):
            return False
        self.user_roles[user_id] = role
        self.vault.save_vault(self.enrolled_templates, self.user_roles)
        return True

    def delete_user(self, user_id: str) -> bool:
        if user_id not in self.enrolled_templates:
            return False
        del self.enrolled_templates[user_id]
        self.user_roles.pop(user_id, None)
        self.vault.save_vault(self.enrolled_templates, self.user_roles)
        return True
