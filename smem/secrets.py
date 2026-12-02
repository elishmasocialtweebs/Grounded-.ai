"""Encryption for the tokens that connectors need (GitHub, Notion, ...).

Tokens are stored encrypted with a key that lives only in the environment (SMEM_SECRET_KEY), never in the database.
The API never returns a stored token.
"""

from __future__ import annotations

from cryptography.fernet import Fernet, InvalidToken


class SecretsDisabled(RuntimeError):
    pass


def generate_key() -> str:
    return Fernet.generate_key().decode()


class SecretBox:
    def __init__(self, key: str = ""):
        # A malformed key is an error at startup, not a surprise later.
        self._fernet = Fernet(key.encode()) if key else None

    @property
    def enabled(self) -> bool:
        return self._fernet is not None

    def encrypt(self, plaintext: str) -> bytes:
        if not self._fernet:
            raise SecretsDisabled("set SMEM_SECRET_KEY to store tokens")
        return self._fernet.encrypt(plaintext.encode())

    def decrypt(self, blob: bytes) -> str:
        if not self._fernet:
            raise SecretsDisabled("set SMEM_SECRET_KEY to use stored tokens")
        try:
            return self._fernet.decrypt(blob).decode()
        except InvalidToken as exc:
            raise SecretsDisabled("the stored token cannot be decrypted with the current SMEM_SECRET_KEY") from exc
