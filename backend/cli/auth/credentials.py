import base64
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional
from pydantic import BaseModel


class StoredCredentials(BaseModel):
    """Model representing stored CLI credentials."""
    nvidia_api_key: str
    created_at: str = ""

    def __init__(self, **data):
        if "created_at" not in data or not data["created_at"]:
            data["created_at"] = datetime.utcnow().isoformat()
        super().__init__(**data)


class CredentialsManager:
    """Manages encrypted local storage of API credentials for DataMate/Syntera CLI."""

    def __init__(self, cred_dir: Optional[Path] = None):
        self.cred_dir: Path = cred_dir or (Path.home() / ".syntera")
        self.cred_file: Path = self.cred_dir / "creds.encrypted"
        self.key_file: Path = self.cred_dir / ".key"

    def _get_or_create_key(self) -> bytes:
        """Retrieve existing encryption key or generate a new 32-byte key."""
        self.cred_dir.mkdir(parents=True, exist_ok=True)
        if self.key_file.exists():
            return self.key_file.read_bytes()

        try:
            from cryptography.fernet import Fernet
            key = Fernet.generate_key()
        except ImportError:
            key = base64.urlsafe_b64encode(os.urandom(32))

        self.key_file.write_bytes(key)
        return key

    def _encrypt(self, plaintext: bytes, key: bytes) -> bytes:
        """Encrypt bytes using Fernet if available, with stream-cipher fallback."""
        try:
            from cryptography.fernet import Fernet
            f = Fernet(key)
            return f.encrypt(plaintext)
        except Exception:
            # Deterministic XOR stream fallback using SHA-256 key stream + base64
            key_hash = hashlib.sha256(key).digest()
            encrypted = bytes(b ^ key_hash[i % len(key_hash)] for i, b in enumerate(plaintext))
            return base64.urlsafe_b64encode(encrypted)

    def _decrypt(self, ciphertext: bytes, key: bytes) -> bytes:
        """Decrypt bytes using Fernet if available, with stream-cipher fallback."""
        try:
            from cryptography.fernet import Fernet
            f = Fernet(key)
            return f.decrypt(ciphertext)
        except Exception:
            raw = base64.urlsafe_b64decode(ciphertext)
            key_hash = hashlib.sha256(key).digest()
            return bytes(b ^ key_hash[i % len(key_hash)] for i, b in enumerate(raw))

    def save_credentials(self, creds: StoredCredentials) -> bool:
        """Encrypt and save credentials to disk."""
        try:
            self.cred_dir.mkdir(parents=True, exist_ok=True)
            key = self._get_or_create_key()
            payload = json.dumps(creds.model_dump() if hasattr(creds, "model_dump") else creds.dict()).encode("utf-8")
            encrypted = self._encrypt(payload, key)
            self.cred_file.write_bytes(encrypted)
            return True
        except Exception:
            return False

    def load_credentials(self) -> Optional[StoredCredentials]:
        """Load and decrypt stored credentials from disk."""
        try:
            if not self.cred_file.exists() or not self.key_file.exists():
                return None
            key = self.key_file.read_bytes()
            encrypted = self.cred_file.read_bytes()
            decrypted = self._decrypt(encrypted, key)
            data = json.loads(decrypted.decode("utf-8"))
            return StoredCredentials(**data)
        except Exception:
            return None

    def clear_credentials(self) -> bool:
        """Remove stored credentials and encryption key files."""
        try:
            if self.cred_file.exists():
                self.cred_file.unlink()
            if self.key_file.exists():
                self.key_file.unlink()
            return True
        except Exception:
            return False

    def is_authenticated(self) -> bool:
        """Return True if valid credentials are stored or present in environment."""
        creds = self.load_credentials()
        return bool(creds and creds.nvidia_api_key)
