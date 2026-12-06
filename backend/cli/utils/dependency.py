import os
import sys
from pathlib import Path
from rich.progress import Progress, SpinnerColumn, TextColumn
from .console import console

def get_intelligence_core():
    # Add backend to path dynamically if needed
    backend_dir = Path(__file__).parent.parent.parent
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
        
    # Synchronize .env.txt -> .env silently without reading/printing secret values
    try:
        from core.env_sync import sync_env_files_silently, get_all_candidate_nvidia_keys
        sync_env_files_silently()
        candidates = get_all_candidate_nvidia_keys()
        if candidates:
            os.environ["NVIDIA_API_KEY"] = candidates[0]
    except Exception:
        pass

    # Load environment variables strictly from project root .env.txt
    from dotenv import load_dotenv
    root_env_txt = backend_dir.parent / '.env.txt'
    if root_env_txt.exists():
        load_dotenv(root_env_txt, override=True)

    # Refresh the cached singleton settings object in core.config so live REPL sessions pick up new keys
    try:
        from core.config import settings as default_settings
        if os.environ.get("NVIDIA_API_KEY"):
            default_settings.NVIDIA_API_KEY = os.environ["NVIDIA_API_KEY"]
    except Exception:
        pass
    
    from core.container import build_container
    
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console, transient=True) as progress:
        progress.add_task(description="Initializing Syntera Intelligence Engine...", total=None)
        container = build_container()
        return container.get_intelligence()
