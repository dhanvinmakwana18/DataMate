from datetime import datetime
from pathlib import Path
from typing import Optional
import os
import typer

from ..auth.credentials import CredentialsManager, StoredCredentials
from ..auth.input import SafeInput
from ..utils.console import console, print_header

app = typer.Typer(help="Authentication and credentials management")


@app.command("login")
def login(
    key: Optional[str] = typer.Option(None, "--key", "-k", help="NVIDIA API Key"),
    save_env: bool = typer.Option(True, "--save-env/--no-save-env", help="Also update DataMate .env.txt file"),
):
    """Authenticate your CLI session with an NVIDIA API key."""
    print_header("Authentication Setup")

    api_key = key
    if not api_key:
        api_key = SafeInput.get_secret("Enter your NVIDIA API Key (nvapi-...)")

    if not api_key or not api_key.strip():
        console.print("[danger]Error: API key cannot be empty.[/danger]")
        raise typer.Exit(code=1)

    api_key = api_key.strip()
    manager = CredentialsManager()
    creds = StoredCredentials(
        nvidia_api_key=api_key,
        created_at=datetime.utcnow().isoformat(),
    )

    if manager.save_credentials(creds):
        console.print("[success]✅ Credentials encrypted and saved successfully.[/success]")
    else:
        console.print("[warning]⚠️ Could not write encrypted credentials store.[/warning]")

    if save_env:
        try:
            project_root = Path(__file__).resolve().parents[3]
            env_path = project_root / ".env.txt"
            lines = []
            if env_path.exists():
                lines = [
                    line for line in env_path.read_text(encoding="utf-8").splitlines()
                    if not line.strip().startswith("NVIDIA_API_KEY=")
                ]
            lines.append(f"NVIDIA_API_KEY={api_key}")
            env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.environ["NVIDIA_API_KEY"] = api_key
        except Exception:
            pass


@app.command("logout")
def logout():
    """Clear stored credentials."""
    manager = CredentialsManager()
    if manager.clear_credentials():
        console.print("[success]✅ Stored credentials cleared.[/success]")
    else:
        console.print("[danger]Failed to clear stored credentials.[/danger]")
        raise typer.Exit(code=1)


@app.command("status")
def status():
    """Check current authentication status."""
    manager = CredentialsManager()
    env_key = os.getenv("NVIDIA_API_KEY")
    if manager.is_authenticated():
        creds = manager.load_credentials()
        masked = "configured" if (creds and creds.nvidia_api_key) else "not set"
        console.print(f"[success]✅ Authenticated via encrypted credential store ({masked})[/success]")
    elif env_key:
        masked = "configured" if env_key else "not set"
        console.print(f"[success]✅ Authenticated via environment variable ({masked})[/success]")
    else:
        console.print("[warning]❌ Not authenticated. Run `datamate login --key <API_KEY>` or set NVIDIA_API_KEY in .env.txt[/warning]")
