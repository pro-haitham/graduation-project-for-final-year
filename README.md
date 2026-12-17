# Anti-Spoofing Facial Authentication System (Days 1-25)

## Overview
Offline-capable, multi-layered biometric authentication system combining **YuNet** face detection, a **36-D Spatial/Chromatic/2D-FFT Passive FAS MLP**, **Randomized 3D Active Liveness**, **SFace** identity recognition, **AES-256-GCM** biometric template encryption, **SHA-256** hash-chained SQLite auditing, and **Role-Based Access Control (RBAC)**.

## Verified Deliverables (Phases 1-5)
- **Phase 1 (Days 1-7):** YuNet 5-point landmark detection, quality filtering, multi-sample enrollment, and SFace cosine verification (`threshold=0.42`).
- **Phase 2 (Days 8-10):** Real/Spoof dataset pipeline (`live`, `spoof_print`, `spoof_replay`) plus external multi-source ingestion (`build_external_fas_dataset.py`: 3,600 balanced `224x224` YuNet face crops, SHA-256 deduplicated, zero split leakage).
- **Phase 3 (Days 11-17 + Combined Retraining):** Two-stage training (Frozen Hidden Warm-up -> Unfrozen Fine-Tuning) with 1:1 balanced local domain adaptation, evaluated under **ISO/IEC 30107-3** (`logs/phase5_combined_fas_evaluation.json`):

| Evaluation Split | Samples | Calibrated Threshold | Accuracy | APCER | BPCER | ACER |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| External Unseen Test (`archive3`) | 700 | `0.4800` | 80.14% | 0.2686 | 0.1286 | 0.1986 |
| Local Webcam Unseen Test | 10 | `0.4800` | 100.00% | 0.0000 | 0.0000 | 0.0000 |

- **Phase 4 (Days 18-22):** Baseline-calibrated 3D Head-Turn, Pupil-Contrast Blink, and Multi-Cue Smile active challenges integrated with 12-frame rolling passive score aggregation (`logs/phase4_integrated_auth_log.csv`).
- **Phase 5 (Days 23-25):**
  - **Day 23 (ISO/IEC 24745 Biometric Encryption):** AES-256-GCM template vault (`src/biometric_vault.py`) with unique 96-bit nonces and `user_id` AAD binding to block template-swapping attacks.
  - **Day 24 (Tamper-Evident Audit & Lockout):** SHA-256 hash-chained SQLite audit ledger (`src/security_audit.py`) with 3-strike anti-brute-force / anti-spoof cooldown lockout.
  - **Day 25 (Role-Based Access Control):** Admin vs. Standard role enforcement (`src/rbac_manager.py`), last-admin protection, and PBKDF2-HMAC-SHA256 (600,000 iterations) fallback admin authentication.

## How to Run (100% Offline)
- Interactive App: `python main.py`
- Security Audit (Days 23-25): `python verify_days_23_to_25.py`
