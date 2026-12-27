"""
AES-256-GCM Zero-Knowledge Encryptor / Decryptor for Private Monitor Webpage & Ledger.

Ensures that even when state files (`docs/encrypted_state.json` and `data/ledger.enc`)
are stored in a repository or static host for 24/7 monitoring, ZERO financial figures,
positions, or AI logs exist in plaintext. The browser decrypts client-side via WebCrypto
using PBKDF2-HMAC-SHA256 (200,000 iterations) + AES-256-GCM.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

PBKDF2_ITERATIONS = 200_000
SALT_BYTES = 16
NONCE_BYTES = 12


def _derive_key(passcode: str, salt: bytes, iterations: int = PBKDF2_ITERATIONS) -> bytes:
    if not passcode or len(passcode.strip()) < 4:
        raise ValueError("MONITOR_PASSCODE must be at least 4 characters long.")
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=iterations,
    )
    return kdf.derive(passcode.encode("utf-8"))


def encrypt_payload(payload: Dict[str, Any], passcode: str) -> Dict[str, Any]:
    """Encrypts a JSON-serializable dict into a WebCrypto-compatible AES-256-GCM envelope."""
    salt = os.urandom(SALT_BYTES)
    nonce = os.urandom(NONCE_BYTES)
    key = _derive_key(passcode, salt, PBKDF2_ITERATIONS)
    aesgcm = AESGCM(key)

    plaintext = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ciphertext_and_tag = aesgcm.encrypt(nonce, plaintext, None)

    return {
        "v": 1,
        "alg": "AES-256-GCM",
        "kdf": "PBKDF2-SHA256",
        "iter": PBKDF2_ITERATIONS,
        "updated_hint": payload.get("last_updated_ist", ""),
        "salt": base64.b64encode(salt).decode("ascii"),
        "iv": base64.b64encode(nonce).decode("ascii"),
        "ct": base64.b64encode(ciphertext_and_tag).decode("ascii"),
    }


def decrypt_payload(envelope: Dict[str, Any], passcode: str) -> Dict[str, Any]:
    """Decrypts an AES-256-GCM envelope created by `encrypt_payload`."""
    salt = base64.b64decode(envelope["salt"])
    nonce = base64.b64decode(envelope["iv"])
    ct = base64.b64decode(envelope["ct"])
    iterations = int(envelope.get("iter", PBKDF2_ITERATIONS))

    key = _derive_key(passcode, salt, iterations)
    aesgcm = AESGCM(key)
    plaintext = aesgcm.decrypt(nonce, ct, None)
    return json.loads(plaintext.decode("utf-8"))


def save_encrypted_json(payload: Dict[str, Any], passcode: str, target_path: str | Path) -> None:
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    envelope = encrypt_payload(payload, passcode)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def load_encrypted_json(target_path: str | Path, passcode: str) -> Dict[str, Any] | None:
    path = Path(target_path)
    if not path.exists():
        return None
    envelope = json.loads(path.read_text(encoding="utf-8"))
    return decrypt_payload(envelope, passcode)
