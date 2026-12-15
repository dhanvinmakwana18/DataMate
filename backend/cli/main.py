import sys
from typing import Optional, List
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

import backend.core.hf_utils
try:
    from backend.core.env_sync import sync_env_files_silently
    sync_env_files_silently()
except Exception:
    pass
import typer
import typer.core
from .commands import auth, analyze, review, build, evolve, memory, chunk, architect, chat, check
from backend.core.logging.config import configure_logging
from .utils.console import console
import logging

# Initialize logging silently for the CLI (file gets DEBUG, console gets WARNING)
configure_logging("datamate-cli", environment="development", console_level=logging.WARNING)


KNOWN_COMMANDS = {
    "chat", "analyze", "check", "review", "build", "evolve", "architect",
    "login", "logout", "status", "doctor", "init", "diff", "undo",
    "auth", "memory", "chunk"
}


def _preprocess_sys_argv():
    """
    Normalizes command-line arguments so direct prompts like:
    `datamate "explain the codebase"` or `datamate "fix bug" -y`
    are seamlessly converted to `--prompt "explain the codebase"`.
    """
    if len(sys.argv) > 1:
        first_arg = sys.argv[1]
        if not first_arg.startswith("-") and first_arg not in KNOWN_COMMANDS:
            prompt_words = []
            rest = []
            for i, a in enumerate(sys.argv[1:], 1):
                if a.startswith("-"):
                    rest = sys.argv[i:]
                    break
                prompt_words.append(a)
            else:
                rest = []
            prompt_str = " ".join(prompt_words)
            sys.argv = [sys.argv[0], "--prompt", prompt_str] + rest


import click

class DataMateClickGroup(typer.core.TyperGroup):
    """
    Custom Typer Click Group that intercepts positional prompt arguments
    when no registered subcommand is matched. Allows `datamate "prompt"`.
    """
    def resolve_command(self, ctx, args):
        if args and args[0] not in self.commands and not args[0].startswith("-"):
            prompt_words = []
            rest = []
            for i, a in enumerate(args):
                if a.startswith("-"):
                    rest = args[i:]
                    break
                prompt_words.append(a)
            else:
                rest = []
            prompt_str = " ".join(prompt_words)
            auto_approve = ("-y" in rest or "--auto-approve" in rest)
            model = None
            if "-m" in rest:
                idx = rest.index("-m")
                if idx + 1 < len(rest):
                    model = rest[idx + 1]
            elif "--model" in rest:
                idx = rest.index("--model")
                if idx + 1 < len(rest):
                    model = rest[idx + 1]

            @click.command(name="autonomous_prompt")
            @click.pass_context
            def _autonomous_prompt_cmd(_ctx):
                from backend.cli.repl import execute_agent_prompt
                execute_agent_prompt(prompt_str, auto_approve=auto_approve, model=model)

            return "autonomous_prompt", _autonomous_prompt_cmd, []
        return super().resolve_command(ctx, args)


class DataMateApp(typer.Typer):
    """Custom Typer app that preprocesses sys.argv on invocation."""
    def __call__(self, *args, **kwargs):
        _preprocess_sys_argv()
        return super().__call__(*args, **kwargs)


def create_app() -> DataMateApp:
    """Create and configure DataMate Typer app"""
    app = DataMateApp(
        cls=DataMateClickGroup,
        name="datamate",
        help="DataMate: Autonomous Data Science & AI Agent Engine (Claude Code & Agy Style)",
        no_args_is_help=False
    )

    # Mount command domains
    app.add_typer(auth.app, name="auth", help="Authentication and credentials")
    app.add_typer(memory.app, name="memory", help="Memory management and semantic recall")
    app.add_typer(chunk.app, name="chunk", help="Advanced semantic chunking for large datasets")

    # For better UX, we'll expose commands directly at the top level
    app.command(name="chat", help=chat.chat.__doc__)(chat.chat)
    app.command(name="analyze", help=analyze.analyze.__doc__)(analyze.analyze)
    app.command(name="check", help=check.check.__doc__)(check.check)
    app.command(name="review", help=review.review.__doc__)(review.review)
    app.command(name="build", help=build.build.__doc__)(build.build)
    app.command(name="evolve", help=evolve.evolve.__doc__)(evolve.evolve)
    app.command(name="architect", help=architect.architect.__doc__)(architect.architect)

    # Top-level auth shortcuts
    app.command(name="login", help="Authenticate your CLI session")(auth.login)
    app.command(name="logout", help="Clear stored credentials")(auth.logout)
    app.command(name="status", help="Check current authentication status")(auth.status)

    # Top-level autonomous tools (Claude Code & Agy parity)
    @app.command(name="doctor", help="Run full environment, API key, and dependency health check")
    def doctor():
        from backend.cli.repl import run_diagnostics
        run_diagnostics()

    @app.command(name="init", help="Initialize DATAMATE.md project guide in current directory")
    def init():
        from backend.cli.repl import initialize_project_context
        ok = initialize_project_context()
        if ok is False:
            raise typer.Exit(code=1)

    @app.command(name="diff", help="View git diff of current changes")
    def diff(cached: bool = typer.Option(False, "--cached", help="View staged changes")):
        from backend.cli.repl import tool_view_diff
        out = tool_view_diff(cached=cached)
        console.print(out, markup=False)

    @app.command(name="undo", help="Revert the last file modification made by DataMate")
    def undo():
        from backend.cli.repl import backup_mgr
        ok, msg = backup_mgr.undo_last()
        color = "green" if ok else "yellow"
        console.print(f"[{color}]{msg}[/{color}]")

    @app.callback(invoke_without_command=True)
    def main(
        ctx: typer.Context,
        prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="Direct prompt to execute autonomously"),
        auto_approve: bool = typer.Option(False, "--auto-approve", "-y", help="Automatically approve tool executions without confirmation"),
        model: Optional[str] = typer.Option(None, "--model", "-m", help="Override active AI model"),
    ):
        """
        DataMate Autonomous Data Science & AI Agent Platform (Claude Code & Agy Style)
        """
        if ctx.invoked_subcommand is None:
            try:
                from backend.cli.repl import interactive_mode, execute_agent_prompt
                if prompt:
                    execute_agent_prompt(prompt, auto_approve=auto_approve, model=model)
                else:
                    interactive_mode(auto_approve=auto_approve, model=model)
            except ImportError as e:
                console.print(f"[danger]Failed to load REPL: {e}[/danger]")

    return app


app = create_app()

if __name__ == "__main__":
    app()
