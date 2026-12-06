import os
import typer
from rich.console import Console
from rich.panel import Panel
from prompt_toolkit import prompt
from prompt_toolkit.styles import Style

console = Console()
app = typer.Typer(help="Interactive conversational analytical session")

@app.callback(invoke_without_command=True)
def chat():
    """Start a persistent interactive analytical session."""
    from backend.core.session.manager import SessionManager
    from backend.core.session.registry import DatasetRegistry
    from backend.core.session.resolver import ContextResolver
    from backend.core.session.cache import ComputationCache
    from backend.orchestration.swarm import SwarmOrchestrator
    
    session_manager = SessionManager()
    session_id = session_manager.start_session()
    
    registry = DatasetRegistry()
    resolver = ContextResolver()
    cache = ComputationCache()
    orchestrator = SwarmOrchestrator(verbose=False)
    
    logo = """[bold cyan]
  DataMate Interactive Session
  [/bold cyan]"""
    console.print(logo)
    console.print(f"[dim]Session ID: {session_id}[/dim]")
    console.print("Commands: [bold]/upload <file>[/bold], [bold]/history[/bold], [bold]/clear[/bold], [bold]/exit[/bold]\n")
    
    style = Style.from_dict({
        'prompt': 'ansicyan bold',
    })
    
    while True:
        try:
            user_input = prompt("DataMate ❯ ", style=style).strip()
            
            if not user_input:
                continue
                
            session_manager.add_message("user", user_input)
            
            # 1. Handle commands
            if user_input.lower() in ("/exit", "exit", "quit"):
                console.print("[dim]Ending session...[/dim]")
                break
                
            if user_input.startswith("/upload "):
                file_path = user_input.replace("/upload ", "").strip()
                try:
                    ds_id, df = registry.register_dataset(file_path)
                    session_manager.set_active_dataset(ds_id)
                    console.print(f"[bold green]✅ Dataset uploaded and activated:[/bold green] {file_path}")
                    console.print(f"[dim]Rows: {len(df)} | Columns: {len(df.columns)}[/dim]")
                    session_manager.add_message("system", f"Dataset {file_path} activated.")
                except Exception as e:
                    console.print(f"[bold red]❌ Upload failed:[/bold red] {e}")
                continue
                
            if user_input.startswith("/history"):
                history = session_manager.get_history()
                for h in history:
                    console.print(f"[bold]{h['role'].upper()}:[/bold] {h['content']}")
                continue
                
            if user_input.startswith("/clear"):
                # Start fresh
                session_id = session_manager.start_session()
                console.print(f"[bold green]Context cleared. New session started.[/bold green] {session_id}")
                continue
                
            # 2. Process Natural Language Analytical Query
            active_ds_id = session_manager.get_active_dataset()
            if not active_ds_id:
                console.print("[yellow]⚠️ No active dataset. Please /upload <file.csv> first.[/yellow]")
                continue
                
            df = registry.get_dataset(active_ds_id)
            if df is None:
                console.print("[bold red]❌ Active dataset file is missing or corrupted.[/bold red]")
                continue
                
            active_metadata = registry.get_metadata(active_ds_id)
            history = session_manager.get_history()
            recent_analyses = session_manager.get_recent_analyses(limit=5)
            
            with console.status("[bold cyan]Resolving Context...[/bold cyan]"):
                intent = resolver.resolve_intent(user_input, history, recent_analyses, active_metadata["schema"])
                
            if intent.get("needs_clarification"):
                reply = intent.get("clarification_message", "Could you clarify which previous result you are referring to?")
                console.print(f"\n[bold cyan]DataMate:[/bold cyan] {reply}")
                session_manager.add_message("system", reply)
                continue
                
            resolved_goal = intent.get("resolved_goal", user_input)
            if intent.get("is_follow_up") and intent.get("reference_result_id"):
                console.print(f"[dim]Context resolved: Follow-up query detected. Goal: '{resolved_goal}'[/dim]")
                # Attempt to use the derived dataset if it exists
                ref_result_id = intent.get("reference_result_id")
                # Look up the result in recent_analyses
                target_ds_id = active_ds_id
                for r in recent_analyses:
                    if r["result_id"] == ref_result_id:
                        # Find if there is a derived dataset id in structured metadata
                        meta = r.get("structured_metadata", {})
                        if "derived_dataset_id" in meta:
                            derived_id = meta["derived_dataset_id"]
                            derived_df = registry.get_dataset(derived_id)
                            if derived_df is not None:
                                df = derived_df
                                target_ds_id = derived_id
                                console.print("[dim]Using filtered subset from previous result.[/dim]")
                        break
            else:
                if resolved_goal != user_input:
                    console.print(f"[dim]Goal resolved: '{resolved_goal}'[/dim]")
                    
            # 3. Check Cache
            fingerprint = active_metadata["fingerprint"]
            cached_result = cache.get(fingerprint, "analyze", resolved_goal, target_ds_id)
            if cached_result:
                console.print("[dim]⚡ Result loaded from cache.[/dim]")
                result = cached_result
            else:
                # 4. Execute Analysis
                with console.status("[bold cyan]Analyzing...[/bold cyan]"):
                    try:
                        result = orchestrator.run_full_stack(
                            goal=resolved_goal, 
                            format_output="terminal", 
                            df_provided=df
                        )
                        # Save to cache
                        cache.put(fingerprint, "analyze", result, resolved_goal, target_ds_id)
                    except Exception as e:
                        console.print(f"[bold red]❌ Analysis failed:[/bold red] {e}")
                        continue
                        
            # 5. Handle output and persist metadata
            from backend.cli.commands.analyze import print_results
            print_results(result, resolved_goal)
            
            # Check if this created a subset we can reference
            derived_ds_id = None
            if result.get("top_records") is not None:
                # Register the subset as a derived dataset
                derived_ds_id = registry.register_derived_dataset(
                    result["top_records"], 
                    active_ds_id, 
                    f"Result of: {resolved_goal}"
                )
                
            # Record analysis
            meta = {}
            if derived_ds_id:
                meta["derived_dataset_id"] = derived_ds_id
                
            session_manager.record_analysis(
                dataset_id=active_ds_id,
                question=user_input,
                objective=resolved_goal,
                filters={}, # Simplified for now
                columns=result.get("display_cols", []),
                analysis_type="descriptive" if result.get("is_descriptive") else "predictive",
                status="success",
                structured_metadata=meta
            )
            
            # Summarize textual insight for chat history
            summary_text = "Analysis completed."
            if result.get("is_descriptive") and result.get("insights"):
                summary_text = "\n".join(result["insights"])
            elif result.get("best_model") != "N/A":
                summary_text = f"Trained {result['best_model']} model."
            session_manager.add_message("system", summary_text)
                
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Ending session...[/dim]")
            break
