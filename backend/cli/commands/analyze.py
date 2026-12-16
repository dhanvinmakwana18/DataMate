import typer
from typing import List, Optional
from pathlib import Path
from ..utils.console import console, print_header
import sys

# Add root path to find core
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

app = typer.Typer(help="Data and file analysis agents")

def print_results(result: dict, goal: str):
    """Renders the analysis result to the terminal beautifully."""
    from rich.panel import Panel
    from rich.table import Table
    from rich.columns import Columns
    from rich.layout import Layout
    
    elapsed = result.get('elapsed_time', 0)
    
    # Application Header
    header = Panel(
        f"[bold cyan]DataMate Analytics Engine[/bold cyan] | Completed in {elapsed}s\n"
        f"[white]Goal:[/white] [italic]{goal}[/italic]",
        border_style="cyan"
    )
    console.print(header)
    
    # Context & Approach
    task_type = "Descriptive Analysis (Deterministic)" if result.get('is_descriptive') else "Predictive Analysis (Machine Learning)"
    console.print(f"⚙️  [bold]Method:[/bold] {task_type}")
    if 'eda_summary' in result:
        console.print(f"📊 [bold]Dataset:[/bold] {result['eda_summary'].get('files', 1)} | [bold]Rows:[/bold] {result['eda_summary'].get('total_rows')} | [bold]Quality:[/bold] {result['eda_summary'].get('data_quality_score', 'N/A')}")
    
    best_model_val = result.get('best_model')
    model_name = None
    model_acc = None

    if isinstance(best_model_val, dict):
        raw_name = best_model_val.get('name')
        if raw_name and str(raw_name).strip().lower() not in ['n/a', 'none', 'unknown', '']:
            model_name = str(raw_name).strip()
            primary_metric = best_model_val.get('primary_metric')
            if primary_metric == 'R²' or (best_model_val.get('accuracy') is None and best_model_val.get('r2') is not None):
                r2_val = best_model_val.get('r2', best_model_val.get('primary_score'))
                if r2_val is not None and isinstance(r2_val, (int, float)):
                    console.print(f"🏆 [bold]Best Model:[/bold] {model_name} (R²: {r2_val:.3f})")
                else:
                    console.print(f"🏆 [bold]Best Model:[/bold] {model_name}")
                model_name = None  # already printed
            else:
                raw_acc = best_model_val.get('accuracy', best_model_val.get('acc', result.get('model_accuracy')))
                if raw_acc is not None and isinstance(raw_acc, (int, float)):
                    model_acc = raw_acc * 100 if raw_acc <= 1.0 else raw_acc
    elif isinstance(best_model_val, str):
        clean_name = best_model_val.strip()
        if clean_name.lower() not in ['n/a', 'none', 'unknown', 'descriptive analysis only', ''] and not result.get('is_descriptive'):
            model_name = clean_name
            raw_acc = result.get('model_accuracy')
            if raw_acc is not None and isinstance(raw_acc, (int, float)):
                model_acc = raw_acc * 100 if raw_acc <= 1.0 else raw_acc

    if model_name:
        if model_acc is not None and model_acc > 0:
            console.print(f"🏆 [bold]Best Model:[/bold] {model_name} (Acc/AUC: {model_acc:.1f}%)")
        else:
            console.print(f"🏆 [bold]Best Model:[/bold] {model_name}")

    target_sel = result.get('target_selection') or {}
    if result.get('requires_target_confirmation'):
        cands = ", ".join(result.get('candidate_targets') or target_sel.get('candidates') or [])
        console.print(f"⚠️  [bold yellow]Target Confirmation Needed:[/bold yellow] {target_sel.get('rationale', 'Ambiguous target column.')}")
        if cands:
            console.print(f"   [dim]Candidate targets: {cands} (re-run with --target <column>)[/dim]")

    # Findings
    bi = result.get('bi_report', result)
    
    if bi.get('insights'):
        console.print("\n[bold yellow]🔍 Key Findings & Insights[/bold yellow]")
        for insight in bi.get('insights', []):
            if insight.startswith("Top 5 records") and result.get('top_records') is not None:
                console.print(f"  [yellow]•[/yellow] [white]{insight}[/white]")
                
                top_records = result['top_records']
                display_cols = result.get('display_cols', top_records.columns)
                
                table = Table(show_header=True, header_style="bold magenta", padding=(0, 2))
                for col in display_cols:
                    table.add_column(col)
                
                for _, row in top_records.iterrows():
                    row_vals = []
                    for col in display_cols:
                        val = row[col]
                        if isinstance(val, (int, float)):
                            row_vals.append(f"{val:,.2f}")
                        else:
                            row_vals.append(str(val))
                    table.add_row(*row_vals)
                    
                console.print(table)
            else:
                console.print(f"  [yellow]•[/yellow] [white]{insight}[/white]")
            
    if bi.get('recommendations'):
        console.print("\n[bold cyan]💡 Actionable Recommendations[/bold cyan]")
        for rec in bi.get('recommendations', []):
            console.print(f"  [cyan]•[/cyan] [white]{rec}[/white]")
            
    if bi.get('roi_projection') and bi.get('roi_projection') != 'N/A':
        console.print(f"\n[bold green]💰 Business Impact:[/bold green] {bi.get('roi_projection')}")
        
    console.print(f"\n[bold white]🏁 Conclusion:[/bold white] {bi.get('final_conclusion', '')}")
    
    report = result.get('report_pdf', 'N/A')
    if report != 'No PDF requested (Terminal Only)':
        console.print(f"\n[bold white]📄 Enterprise Report Saved To:[/bold white] {report}")

@app.command("analyze")
def analyze(
    file_paths: Optional[List[str]] = typer.Argument(None, help="Local path(s) to the file/dataset to analyze"),
    agent: str = typer.Option("datamate", "--agent", "-a", help="Which premium agent to use"),
    goal: str = typer.Option(None, "--goal", "-g", help="Specific goal for the analysis"),
    source: Optional[str] = typer.Option(None, "--source", help="External source: kaggle, github, api, warehouse"),
    dataset: Optional[str] = typer.Option(None, "--dataset", help="Kaggle dataset name (e.g. arashnic/hr-analytics-job-change-of-datamates)"),
    repo: Optional[str] = typer.Option(None, "--repo", help="GitHub repo/path or raw URL"),
    endpoint: Optional[str] = typer.Option(None, "--endpoint", help="API endpoint URL"),
    query: Optional[str] = typer.Option(None, "--query", help="SQL query for warehouse"),
    compare: Optional[str] = typer.Option(None, "--compare", help="Comma-separated sources e.g. kaggle:titanic,local:data.csv"),
    full_stack: bool = typer.Option(False, "--full-stack", help="Run Phase 3 Orchestrator pipeline (FE -> Eval -> BI)"),
    no_preview: bool = typer.Option(False, "--no-preview", help="Disable PREVIEW sampling of large datasets (analyze every row)"),
    target: Optional[str] = typer.Option(None, "--target", "-t", help="Explicit target column name for predictive modeling"),
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint", help="Path to checkpoint DB to resume from"),
    save_checkpoint: bool = typer.Option(False, "--save-checkpoint", help="Save execution state to DB for resuming later"),
    format_output: Optional[str] = typer.Option(None, "--format", "-f", help="Output format: 'pdf' (default), 'terminal', or 'csv'"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed diagnostic logs")
):
    """
    Analyze datasets from multiple sources (Local, Kaggle, GitHub, APIs, Warehouses).
    """
    
    # --- USER EXPERIENCE (UX) IMPROVEMENT ---
    # Catch if the user forgot to provide any data before we even try to load things
    if not file_paths and not source and not compare:
        console.print("\n[yellow]⚠️  Wait a minute! You forgot to provide a dataset.[/yellow]")
        console.print("You must tell DataMate what you want to analyze. Here are a few ways to do it:\n")
        console.print("  [bold cyan]1. Local File:[/bold cyan]  datamate analyze my_data.csv")
        console.print("  [bold cyan]2. Full Path:[/bold cyan]   datamate analyze C:\\Users\\Name\\Downloads\\data.csv")
        console.print("  [bold cyan]3. Kaggle:[/bold cyan]      datamate analyze --source kaggle --dataset some/dataset")
        console.print("\nType [bold]datamate analyze --help[/bold] to see all available options.\n")
        raise typer.Exit(code=1)

    print_header(f"{agent.replace('-', ' ').title()} Analysis")
    
    final_files = []
    from backend.core.data_ingestion import DataIngestionManager
    ingestion_manager = DataIngestionManager()
    
    with console.status("[bold blue]Resolving datasets and ingesting data...") as status:
        try:
            if compare:
                console.print(f"[info]Fetching comparative sources:[/info] {compare}")
                final_files.extend(ingestion_manager.resolve_compare(compare))
            elif source:
                console.print(f"[info]Fetching from source:[/info] {source}")
                fetched = ingestion_manager.resolve_sources(source, dataset, repo, endpoint, query)
                final_files.extend(fetched)
                
            if file_paths:
                # UX: Warn if they probably forgot quotes around their goal
                if len(file_paths) > 2 and not any(fp.startswith("http") for fp in file_paths) and not Path(file_paths[0]).exists():
                    console.print("[yellow]⚠️  Notice: It looks like you passed a sentence without quotes. If you are using --goal, make sure to wrap your prompt in \"quotes\".[/yellow]\n")
                    
                for fp in file_paths:
                    path_str = str(fp).replace("\\", "/") # Fix windows mangling if any
                    if path_str.startswith("http://") or path_str.startswith("https://"):
                        if "kaggle.com/datasets/" in path_str:
                            ds_name = path_str.split("datasets/")[-1].strip("/")
                            console.print(f"[info]Auto-detected Kaggle URL, downloading dataset:[/info] {ds_name}")
                            final_files.extend(ingestion_manager.fetch_kaggle(ds_name))
                        else:
                            console.print(f"[info]Auto-detected URL input:[/info] {path_str}")
                            final_files.extend(ingestion_manager.fetch_url(path_str))
                    elif path_str.startswith("datasets/") and len(path_str.split("/")) == 3:
                        # User copied the URL but missed the "https://www.kaggle.com/" part
                        ds_name = path_str.replace("datasets/", "").strip("/")
                        console.print(f"[info]Auto-detected partial Kaggle path, downloading dataset:[/info] {ds_name}")
                        final_files.extend(ingestion_manager.fetch_kaggle(ds_name))
                    elif Path(path_str).exists():
                        final_files.append(path_str)
                    else:
                        console.print(f"[warning]Warning: Local file {fp} not found.[/warning]")
                        
            if not final_files:
                console.print("[danger]Error: No valid datasets resolved.[/danger]")
                raise typer.Exit(code=1)
                
        except Exception as e:
            console.print(f"[danger]Ingestion Error:[/danger] {str(e)}")
            raise typer.Exit(code=1)
            
    console.print(f"[info]Datasets ready for analysis:[/info] {len(final_files)} file(s) resolved.")
    
    try:
        from backend.core.durability.sqlite_store import DurabilityStore
        store = DurabilityStore()
        
        workflow_id = f"analyze_{final_files[0].split('/')[-1]}_{agent}"
        
        if checkpoint:
            console.print(f"[info]Resuming workflow '{workflow_id}' from checkpoint...[/info]")
            state = store.resume_workflow(workflow_id)
            if state:
                console.print(f"[bold green]Resumed at phase: {state['phase']}[/bold green]")
            else:
                console.print(f"[warning]No checkpoint found for '{workflow_id}'. Starting fresh.[/warning]")
                
        # UX IMPROVEMENT: If a custom goal is provided, auto-upgrade to the Full-Stack Swarm for MNC-level insights
        if full_stack or goal:
            from backend.orchestration.swarm import SwarmOrchestrator
            msg = "[bold green]Swarm Orchestrator running Phase 3 Full-Stack Pipeline (MNC-level Insights)..." if not goal else f"[bold green]Swarm Orchestrator optimizing for goal: '{goal}'..."
            with console.status(msg) as status:
                try:
                    orchestrator = SwarmOrchestrator(verbose=verbose)
                    result = orchestrator.run_full_stack(final_files, goal, format_output=format_output)
                except Exception as e:
                    import traceback
                    import sys
                    
                    exc_type, exc_value, exc_traceback = sys.exc_info()
                    tb = traceback.extract_tb(exc_traceback)
                    
                    # Find the last actual agent/backend file (not stdlib)
                    crash_file = "Unknown"
                    crash_line = "Unknown"
                    for frame in reversed(tb):
                        if "backend" in frame.filename or "syntera" in frame.filename:
                            crash_file = frame.filename
                            crash_line = frame.lineno
                            break
                            
                    # 1. Developer Diagnostics
                    console.print("\n[dim]=== DEVELOPER DIAGNOSTICS ===[/dim]")
                    console.print(f"[dim]File: {crash_file}:{crash_line}[/dim]")
                    console.print(f"[dim]Exception: {str(e)}[/dim]")
                    console.print(f"[dim]{''.join(traceback.format_exception(exc_type, exc_value, exc_traceback))}[/dim]")
                    console.print("[dim]===============================[/dim]\n")
                    
                    # 2. Human-Readable CLI Output
                    console.print("[bold red][PROBLEM DETECTED][/bold red]")
                    console.print(f"[bold white]What happened:[/bold white] DataMate encountered an unexpected software error while analyzing your dataset.")
                    console.print(f"[bold white]Why it happened:[/bold white] A required process crashed in the orchestration pipeline (Error: {type(e).__name__}).")
                    console.print(f"[bold white]Impact:[/bold white] The current analytical run could not be completed.")
                    console.print(f"[bold white]Action:[/bold white] Halting execution to prevent corrupted or hallucinated results.")
                    console.print(f"[bold white]Next step:[/bold white] Review the Developer Diagnostics above or try a different dataset.")
                    console.print(f"[bold white]Status:[/bold white] [red]Failed[/red]")
                    
                    raise typer.Exit(code=1)
        else:
            from backend.agents.datamate import DataMateAgent
            with console.status(f"[bold green]Agent {agent} is crunching numbers across {len(final_files)} dataset(s)...") as status:
                ds_agent = DataMateAgent()
                analysis_mode = "compare" if compare else "aggregate"
                result = ds_agent.analyze(final_files, goal, mode=analysis_mode, preview=not no_preview, target=target)
        
        if save_checkpoint:
            store.save_checkpoint(workflow_id, "complete", result)
            console.print(f"[info]Workflow state saved to checkpoint.[/info]")
            
        if 'error' in result:
            console.print(f"[danger]Analysis Failed:[/danger] {result['error']}")
        else:
            print_results(result, goal)
            
    except ImportError as e:
        console.print(f"[danger]DataMateAgent module not found or incomplete. Details: {e}[/danger]")
        raise typer.Exit(code=1)
