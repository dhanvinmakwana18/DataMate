import typer
from typing import Optional
from ..utils.console import console, print_header

app = typer.Typer(help="Memory management and semantic recall")

@app.command("show")
def show():
    """
    Show what the system has learned in Semantic Memory.
    """
    print_header("Memory Manager")
    console.print("[info]Accessing Semantic Memory...[/info]")
    try:
        from backend.core.memory import semantic_memory
        
        console.print("\n[bold green]Semantic Knowledge Graph:[/bold green]")
        if not semantic_memory.knowledge:
            console.print("[warning]Semantic Memory is currently empty. Run agents to build knowledge.[/warning]")
        else:
            for domain, patterns in semantic_memory.knowledge.items():
                console.print(f"  [bold cyan]Domain:[/bold cyan] {domain}")
                for pattern in patterns:
                    console.print(f"    - {pattern}")
                    
    except ImportError as e:
        console.print(f"[warning]Memory module is currently unavailable: {e}[/warning]")

@app.command("recall-similar")
def recall_similar(
    workflow_id: str = typer.Argument(..., help="The workflow ID to recall similar past runs for"),
    top_k: int = typer.Option(3, "--top-k", "-k", help="Number of similar runs to return")
):
    """
    Recall similar past runs using Episodic Memory.
    """
    print_header("Memory Recall")
    console.print(f"[info]Searching Episodic Memory for runs similar to '{workflow_id}'...[/info]")
    try:
        from backend.core.memory import episodic_memory
        
        # In a real scenario, recall_similar might use embeddings. Since we're using mock semantic distance,
        # we'll look up by a string keyword for this CLI wrapper.
        results = episodic_memory.recall_similar(workflow_id, top_k=top_k)
        
        if not results:
            console.print(f"[warning]No similar episodes found for '{workflow_id}'.[/warning]")
        else:
            console.print(f"\n[bold green]Found {len(results)} similar past execution(s):[/bold green]")
            for i, res in enumerate(results):
                console.print(f"  [bold cyan]{i+1}. Workflow ID:[/bold cyan] {res.get('workflow_id', 'Unknown')}")
                metrics = res.get('metrics', {})
                if metrics:
                    console.print(f"     Metrics: {metrics}")
                
    except ImportError as e:
        console.print(f"[warning]Memory module is currently unavailable: {e}[/warning]")

if __name__ == "__main__":
    app()
