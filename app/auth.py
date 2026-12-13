"""Demo roles from API keys. This is not SSO.

.env:  API_KEYS=key-one:designer,key-two:viewer
       DEFAULT_ROLE=viewer      # role when no key is sent (designer if unset)
"""
import os

from fastapi import Header, HTTPException


def current_role(x_api_key: str | None = Header(default=None)) -> str:
    if x_api_key is None:
        return os.getenv("DEFAULT_ROLE", "designer")
    keys = dict(pair.strip().split(":", 1) for pair in os.getenv("API_KEYS", "").split(",") if ":" in pair)
    if x_api_key not in keys:
        raise HTTPException(401, "Unknown API key.")
    return keys[x_api_key]
