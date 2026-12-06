import typer
from pathlib import Path
from ..utils.console import console, print_header

app = typer.Typer(help="Advanced semantic chunking for large datasets")

@app.command("semantic")
def semantic(
    file_path: Path = typer.Argument(..., help="Path to the dataset (e.g. input.csv)"),
    chunk_size: int = typer.Option(1000, "--size", "-s", help="Target approximate size for semantic chunks")
):
    """
    Chunk large datasets semantically based on natural breakpoints.
    """
    print_header("Semantic Chunker")
    
    if not file_path.exists():
        console.print(f"[danger]File {file_path} not found.[/danger]")
        raise typer.Exit(code=1)
        
    console.print(f"[info]Analyzing {file_path} for semantic boundaries...[/info]")
    try:
        from backend.core.rag.advanced_chunking import SemanticChunker
        import pandas as pd
        
        chunker = SemanticChunker(chunk_size=chunk_size)
        df = pd.read_csv(file_path)
        
        # Convert df to list of strings (row representations) for chunking
        string_data = df.apply(lambda row: ' '.join(row.astype(str)), axis=1).tolist()
        
        chunks = chunker.chunk_semantically(string_data)
        
        console.print(f"[bold green]Success:[/bold green] Split {len(df)} rows into {len(chunks)} semantic chunks.")
        
        # Print a small summary of the chunks
        for i, chunk in enumerate(chunks[:3]):
            console.print(f"  - Chunk {i+1}: {len(chunk)} rows")
        if len(chunks) > 3:
            console.print(f"  ... and {len(chunks) - 3} more chunks.")
            
    except ImportError as e:
        console.print(f"[warning]Failed to load SemanticChunker: {e}[/warning]")

if __name__ == "__main__":
    app()
