import typer


def evolve(
    agent_name: str = typer.Argument(..., help="Name of the agent to evolve"),
    metric: str = typer.Option("accuracy", help="Metric to optimize for"),
    max_iterations: int = typer.Option(5, help="Max iterations for evolution loop")
):
    """
    Autonomously evolve and improve an existing agent using Nemotron-3-Ultra.
    """
    from orchestration.evolution import AutonomousEvolutionLoop
    from orchestration.nemotron import NemotronOrchestrator
    typer.echo(f"Syntera » Initiating Evolution Engine for '{agent_name}'")
    
    try:
        orchestrator = NemotronOrchestrator()
        loop = AutonomousEvolutionLoop(
            agent_name=agent_name,
            orchestrator=orchestrator,
            metric=metric,
            max_iterations=max_iterations,
            convergence_threshold=0.01
        )
        
        typer.echo("[Orchestrator] Running isolated evolution pipeline...")
        # Since we are running generically from CLI without dataset specifics
        final_score, final_code = loop.run(dataset=[], target_col=None)
        
        typer.echo("\n[Orchestrator] Evolution pipeline complete.")
        typer.echo(f"Final Score: {final_score}")
        
    except Exception as e:
        typer.echo(f"[Error] Evolution Engine failed: {e}")
