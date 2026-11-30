"""chess_bot - local-first chess post-game analyzer and coach."""

from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint delegating to chess_bot.cli.main."""
    from chess_bot.cli import main as cli_main

    return cli_main(argv)


__all__ = ["main"]
