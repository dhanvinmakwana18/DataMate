import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

import typer
from rich.console import Console
from backend.core.container import ApplicationContainer
from backend.core.config import Settings
import structlog
from typing import Optional

log = structlog.get_logger()

# ✅ GLOBAL VARIABLES (accessible everywhere)
_console: Optional[Console] = None
_container: Optional[ApplicationContainer] = None

def get_console() -> Console:
    """Get or create console instance"""
    global _console
    if _console is None:
        _console = Console()
    return _console

def get_container() -> Optional[ApplicationContainer]:
    """Get container"""
    global _container
    return _container

def set_container(container: ApplicationContainer) -> None:
    """Set container"""
    global _container
    _container = container

# ✅ Create app
app = typer.Typer(help="DataMate: Autonomous Data Science Agent")

@app.callback()
def setup():
    """Setup before any command"""
    global _container
    
    try:
        # Settings() automatically checks .env first
        settings = Settings()
        
        # Only initialize the container if we found an API key somewhere
        if settings.NVIDIA_API_KEY:
            log.debug("credentials_found", source="env_or_storage")
            _container = ApplicationContainer(settings=settings)
    except Exception as e:
        pass

@app.command()
def hy(query: str = typer.Argument(None, help="Query for Nemotron")):
    """Talk to Nemotron"""
    console = get_console()  # ✅ GET console
    container = get_container()  # ✅ GET container
    
    if not container:
        console.print("[red]❌ Not authenticated[/red]")
        console.print("[yellow]Please add NVIDIA_API_KEY to your .env file[/yellow]")
        return
    
    if not query:
        console.print("[yellow]Enter query (or type 'exit' to quit):[/yellow]")
        try:
            query = input("> ").strip()
            if query.lower() == "exit":
                return
        except KeyboardInterrupt:
            console.print("\n[yellow]Cancelled[/yellow]")
            return
    
    console.print("[blue]🤔 Nemotron thinking...[/blue]")
    
    try:
        intelligence = container.get_intelligence()
        response = intelligence.generate(
            prompt=query,
            max_tokens=4096
        )
        
        console.print()
        console.print("[green]" + response.content + "[/green]")
        console.print()
        
    except Exception as e:
        err_str = str(e)
        if "401" in err_str or "Authentication" in err_str:
            console.print("[red]❌ Authentication Failed: Your NVIDIA_API_KEY in the .env file is missing or invalid.[/red]")
        else:
            console.print(f"[red]❌ Error: {err_str}[/red]")

@app.command()
def analyze(
    url: str = typer.Option(..., help="Data source URL"),
    goal: str = typer.Option(..., help="Analysis goal")
):
    """Analyze data"""
    console = get_console()
    container = get_container()
    
    if not container:
        console.print("[red]❌ Not authenticated[/red]")
        console.print("[yellow]Please add NVIDIA_API_KEY to your .env file[/yellow]")
        return
    
    console.print(f"[blue]📊 Analyzing: {url}[/blue]")
    console.print()
    
    try:
        datamate_agent = container.get_capability("datamate")
        console.print("[yellow]⏳ Processing...[/yellow]")
        result = datamate_agent.analyze(url=url, goal=goal)
        
        console.print(f"[green]✅ Complete![/green]")
        log.info("analysis_complete")
        
    except Exception as e:
        err_str = str(e)
        if "401" in err_str or "Authentication" in err_str:
            console.print("[red]❌ Authentication Failed: Your NVIDIA_API_KEY in the .env file is missing or invalid.[/red]")
        else:
            console.print(f"[red]❌ Error: {err_str}[/red]")

@app.command()
def architect(query: str = typer.Option(..., help="Architecture question")):
    """Review codebase"""
    console = get_console()
    container = get_container()
    
    if not container:
        console.print("[red]❌ Not authenticated[/red]")
        console.print("[yellow]Please add NVIDIA_API_KEY to your .env file[/yellow]")
        return
    
    console.print("[blue]🔍 Analyzing...[/blue]")
    
    try:
        intelligence = container.get_intelligence()
        response = intelligence.generate(
            system_prompt="You are a senior architect.",
            prompt=query,
            max_tokens=4096
        )
        
        console.print()
        console.print("[green]" + response.content + "[/green]")
        
    except Exception as e:
        err_str = str(e)
        if "401" in err_str or "Authentication" in err_str:
            console.print("[red]❌ Authentication Failed: Your NVIDIA_API_KEY in the .env file is missing or invalid.[/red]")
        else:
            console.print(f"[red]❌ Error: {err_str}[/red]")

@app.command()
def version():
    """Version"""
    console = get_console()
    console.print("[bold blue]DataMate v1.0.0[/bold blue]")

if __name__ == "__main__":
    app()
