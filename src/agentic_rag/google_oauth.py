"""Google OAuth helpers for Gmail and Calendar MCP access tokens."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

load_dotenv()

SCOPES = (
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/calendar.calendarlist.readonly",
    "https://www.googleapis.com/auth/calendar.events.readonly",
)
DEFAULT_REDIRECT_URI = "http://localhost:8765/"
DEFAULT_TOKEN_PATH = "./data/google_token.json"


def google_oauth_configured() -> bool:
    """Return True when a Google OAuth client ID and secret are set."""
    return bool((os.getenv("GOOGLE_CLIENT_ID") or "").strip()) and bool(
        (os.getenv("GOOGLE_CLIENT_SECRET") or "").strip()
    )


def redirect_uri() -> str:
    """Return the local OAuth callback URI registered on the Google client."""
    return (os.getenv("GOOGLE_OAUTH_REDIRECT_URI") or DEFAULT_REDIRECT_URI).strip()


def token_path() -> Path:
    """Return the local file used to cache the Google user token."""
    return Path((os.getenv("GOOGLE_TOKEN_PATH") or DEFAULT_TOKEN_PATH).strip())


def client_config() -> dict[str, Any]:
    """Build the Google OAuth client config from environment variables."""
    client_id = (os.getenv("GOOGLE_CLIENT_ID") or "").strip()
    client_secret = (os.getenv("GOOGLE_CLIENT_SECRET") or "").strip()
    if not client_id or not client_secret:
        raise ValueError("GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET must be set")
    return {
        "web": {
            "client_id": client_id,
            "client_secret": client_secret,
            "project_id": (os.getenv("GOOGLE_PROJECT_ID") or "").strip(),
            "auth_uri": (
                os.getenv("GOOGLE_AUTH_URI") or "https://accounts.google.com/o/oauth2/auth"
            ).strip(),
            "token_uri": (
                os.getenv("GOOGLE_TOKEN_URI") or "https://oauth2.googleapis.com/token"
            ).strip(),
            "redirect_uris": [redirect_uri()],
        }
    }


def save_credentials(credentials: Credentials) -> None:
    """Write the Google user token to the local cache file."""
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(credentials.to_json(), encoding="utf-8")


def load_credentials() -> Credentials | None:
    """Load a cached Google token and refresh it when needed."""
    path = token_path()
    if not path.exists():
        return None
    credentials = Credentials.from_authorized_user_file(str(path), list(SCOPES))
    if credentials.valid:
        return credentials
    if credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
        save_credentials(credentials)
        return credentials
    return None


def run_oauth_flow() -> Credentials:
    """Open a browser, complete Google consent, and cache the user token."""
    parsed = urlparse(redirect_uri())
    port = parsed.port or 8765
    flow = InstalledAppFlow.from_client_config(client_config(), list(SCOPES))
    credentials = flow.run_local_server(
        host=parsed.hostname or "localhost",
        port=port,
        access_type="offline",
        prompt="consent",
    )
    save_credentials(credentials)
    return credentials


def get_access_token(*, allow_interactive: bool = False) -> str:
    """Return a valid Google access token for Gmail and Calendar MCP calls."""
    credentials = load_credentials()
    if credentials is None and allow_interactive:
        credentials = run_oauth_flow()
    if credentials is None or not credentials.token:
        raise ValueError(
            "Google OAuth token is missing. Add the redirect URI "
            f"{redirect_uri()} to the Google OAuth client, then run: "
            "uv run python -m agentic_rag.google_oauth"
        )
    return credentials.token


def main() -> int:
    """Run the local Google OAuth consent flow and cache the token."""
    credentials = run_oauth_flow()
    print(f"Saved Google OAuth token to {token_path()}")
    print("Access token ready" if credentials.token else "No access token returned")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
