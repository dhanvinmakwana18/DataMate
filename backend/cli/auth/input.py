from typing import Optional
import typer
from rich.prompt import Prompt, Confirm


class SafeInput:
    """Safe terminal input helper for CLI prompts and secret keys."""

    @staticmethod
    def get_text(
        prompt_text: str,
        default: Optional[str] = None,
        password: bool = False,
        show_default: bool = True,
    ) -> str:
        """Prompt user for text input safely."""
        try:
            val = Prompt.ask(
                prompt_text,
                default=default,
                password=password,
                show_default=show_default,
            )
            return (val or "").strip()
        except (KeyboardInterrupt, EOFError):
            raise typer.Abort()

    @staticmethod
    def get_secret(prompt_text: str = "Enter API Key") -> str:
        """Prompt user for secret/password input without echoing characters."""
        return SafeInput.get_text(prompt_text, password=True, show_default=False)

    @staticmethod
    def confirm(prompt_text: str, default: bool = False) -> bool:
        """Ask a yes/no confirmation question."""
        try:
            return Confirm.ask(prompt_text, default=default)
        except (KeyboardInterrupt, EOFError):
            return False
