import typer
from typing import Optional
from pathlib import Path
import os
import fnmatch
from ..utils.console import console, print_header
from ..utils.dependency import get_intelligence_core
from backend.intelligence.contracts import TaskComplexity

app = typer.Typer(help="Senior AI Engineer Codebase Tool")

def build_tree(dir_path: Path, ignore_patterns: list, prefix: str = "") -> str:
    """Recursively builds a tree string of the directory, ignoring junk."""
    tree_str = ""
    try:
        items = sorted(list(dir_path.iterdir()), key=lambda x: (not x.is_dir(), x.name))
        # Filter items
        filtered_items = []
        for item in items:
            if any(fnmatch.fnmatch(item.name, pat) for pat in ignore_patterns):
                continue
            filtered_items.append(item)
            
        for index, item in enumerate(filtered_items):
            connector = "├── " if index < len(filtered_items) - 1 else "└── "
            tree_str += f"{prefix}{connector}{item.name}\n"
            if item.is_dir():
                extension = "│   " if index < len(filtered_items) - 1 else "    "
                tree_str += build_tree(item, ignore_patterns, prefix + extension)
    except Exception:
        pass
    return tree_str

def gather_code_context(dir_path: Path, max_files=20, max_chars=100000) -> str:
    """Gathers Python code context to feed to Nemotron."""
    ignore_dirs = {'.venv', 'venv', 'node_modules', '__pycache__', '.git', 'artifacts', 'data', 'dist', 'build'}
    code_str = ""
    chars_read = 0
    
    # Priority folders to read
    priority_dirs = ['backend/core', 'backend/agents', 'backend/cli', 'syntera_mcp']
    
    files_to_read = []
    for root, dirs, files in os.walk(dir_path):
        # Mutate dirs in-place to skip ignored directories
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        
        for file in files:
            if file.endswith('.py') or file.endswith('.toml') or file.endswith('.md'):
                full_path = Path(root) / file
                files_to_read.append(full_path)
                
    # Sort files to prioritize core logic
    def score_file(f: Path):
        s = str(f)
        score = 0
        if 'core' in s: score -= 10
        if 'agents' in s: score -= 8
        if 'mcp' in s: score -= 5
        if f.suffix == '.py': score -= 2
        return score
        
    files_to_read.sort(key=score_file)
    
    for f in files_to_read[:max_files]:
        if chars_read >= max_chars:
            break
        try:
            with open(f, 'r', encoding='utf-8') as file_obj:
                content = file_obj.read()
                code_str += f"\n\n--- FILE: {f.relative_to(dir_path)} ---\n"
                code_str += content
                chars_read += len(content)
        except Exception:
            continue
            
    return code_str

@app.command("architect")
def architect(
    question: str = typer.Argument(..., help="What do you want the Senior Engineer to do?"),
    target_dir: str = typer.Option(None, "--dir", "-d", help="Directory to analyze"),
):
    """
    Acts as Claude Code/Cursor: Reads your entire local project and gives Senior AI Engineer advice.
    """
    print_header("Senior AI Architect (Nemotron 550B Mode)")
    
    # Auto-detect project directory (avoid scanning all of HOME if launched from ~)
    if not target_dir:
        cwd_path = Path(".").resolve()
        if cwd_path == Path.home().resolve():
            base_path = Path(__file__).resolve().parents[3]
        else:
            base_path = cwd_path
    else:
        base_path = Path(target_dir).resolve()
        
    if not base_path.exists():
        console.print(f"[danger]Error: Directory {base_path} not found.[/danger]")
        raise typer.Exit(code=1)
        
    with console.status(f"[bold blue]Scanning Project Architecture ({base_path.name})...[/bold blue]"):
        ignore_pats = ['*.pyc', '__pycache__', '.venv', 'venv', 'node_modules', '.git', '*.csv', '*.pdf', 'data', 'artifacts']
        tree_structure = build_tree(base_path, ignore_pats)
        
        console.print("[dim]Project map generated. Ingesting codebase into Nemotron's memory...[/dim]")
        code_context = gather_code_context(base_path)
        
    with console.status("[bold red]Nemotron is analyzing your codebase...[/bold red]"):
        try:
            core = get_intelligence_core()
            
            system_prompt = (
                "You are an autonomous AI Data Scientist with 3-5 years of mid-level industry experience. "
                "You have been granted read access to the user's local filesystem. "
                "You will be provided with the Project Directory Tree and the raw code of key files. "
                "Your job is to answer the user's question, provide realistic architectural guidance, "
                "and output solid, working code that fits into their existing structure. "
                "Write clean, practical Python code, analyze data realistically, and provide mid-level, actionable insights."
            )
            
            # Construct the massive mega-prompt
            mega_prompt = f"""
USER QUESTION: {question}

=======================================
PROJECT DIRECTORY TREE:
=======================================
{tree_structure}

=======================================
KEY FILE CONTENTS (Context):
=======================================
{code_context}

Analyze my codebase and answer my question with Senior Engineer-level precision.
"""

            response = core.generate(
                prompt=mega_prompt,
                system_prompt=system_prompt,
                complexity=TaskComplexity.COMPLEX, 
                temperature=0.2,
                max_tokens=2048
            )
            
            console.print("\n[bold red]Nemotron 3 Ultra (Senior Architect):[/bold red]")
            
            content = getattr(response, 'content', str(response))
            if not content or str(content).strip() == "":
                console.print("[yellow]Nemotron returned an empty response. The codebase context might be too large (Token Limit Exceeded) or the API timed out.[/yellow]")
                console.print(f"[dim]Context size sent: {len(mega_prompt)} characters.[/dim]")
            else:
                console.print(content)
            
        except Exception as e:
            console.print(f"[danger]Failed to connect to Nemotron. (Error: {e})[/danger]")
            raise typer.Exit(code=1)
