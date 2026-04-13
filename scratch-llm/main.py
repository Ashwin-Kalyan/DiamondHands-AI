#!/usr/bin/env -S /Users/ashwin/Desktop/GitHub/DiamondHands-AI/scratch-llm/.venv/bin/python3
"""
DiamondHands Scratch LLM — Terminal chatbot
GPT transformer built from scratch in raw NumPy. No API, no ML frameworks.
"""

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
from rich.prompt import Prompt
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.markdown import Markdown
from rich import box

from chatbot import FinanceBot

console = Console()

BRAND = "gold1"
GREEN = "green3"
DIM = "grey50"
RED = "red3"
CYAN = "cyan3"
BLUE = "dodger_blue2"


def print_banner():
    lines = [
        "  ██████╗ ██╗ █████╗ ███╗   ███╗ ██████╗ ███╗   ██╗██████╗ ",
        "  ██╔══██╗██║██╔══██╗████╗ ████║██╔═══██╗████╗  ██║██╔══██╗",
        "  ██║  ██║██║███████║██╔████╔██║██║   ██║██╔██╗ ██║██║  ██║",
        "  ██║  ██║██║██╔══██║██║╚██╔╝██║██║   ██║██║╚██╗██║██║  ██║",
        "  ██████╔╝██║██║  ██║██║ ╚═╝ ██║╚██████╔╝██║ ╚████║██████╔╝",
        "  ╚═════╝ ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝ ╚═════╝ ╚═╝  ╚═══╝╚═════╝ ",
        "  ██╗  ██╗ █████╗ ███╗   ██╗██████╗ ███████╗    █████╗ ██╗  ",
        "  ██║  ██║██╔══██╗████╗  ██║██╔══██╗██╔════╝   ██╔══██╗██║  ",
        "  ███████║███████║██╔██╗ ██║██║  ██║███████╗   ███████║██║  ",
        "  ██╔══██║██╔══██║██║╚██╗██║██║  ██║╚════██║   ██╔══██║██║  ",
        "  ██║  ██║██║  ██║██║ ╚████║██████╔╝███████║   ██║  ██║██║  ",
        "  ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝╚═════╝ ╚══════╝   ╚═╝  ╚═╝╚═╝  ",
        "                                                               ",
        "        L L M   ·   F I N A N C E   ·   F R O M   S C R A T C H",
    ]
    t = Text("\n")
    for line in lines:
        t.append(line + "\n", style=f"bold {BRAND}")
    console.print(t)
    console.print(Panel.fit(
        f"[{DIM}]GPT transformer in raw NumPy  ·  "
        f"No PyTorch  ·  No APIs  ·  "
        f"Live web search included[/{DIM}]",
        border_style=BRAND, padding=(0, 2),
    ))
    console.print()


def print_help():
    from rich.table import Table
    t = Table(box=box.ROUNDED, border_style=BRAND,
              header_style=f"bold {BRAND}", padding=(0, 2))
    t.add_column("Command", style=f"bold {GREEN}", width=16)
    t.add_column("Description")
    rows = [
        ("/help",    "Show this menu"),
        ("/search",  "Force a live web search (e.g. /search NVDA earnings)"),
        ("/train N", "Continue training for N more steps (default 200)"),
        ("/status",  "Show model info and parameter count"),
        ("/reset",   "Clear conversation history"),
        ("/exit",    "Quit"),
    ]
    for cmd, desc in rows:
        t.add_row(cmd, desc)
    console.print()
    console.print(t)
    console.print(
        f"\n[{DIM}]Prefix any question with 'search' to trigger "
        f"live web lookup: 'search current fed funds rate'[/{DIM}]\n"
    )


def run_training(bot: FinanceBot, steps: int):
    """Run additional training steps with a live progress display."""
    console.print(
        f"\n[{BRAND}]Training for {steps} steps...[/{BRAND}]"
    )

    log_lines = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=30),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
        transient=True,
    ) as prog:
        task = prog.add_task("Training", total=steps)

        def cb(step, loss, msg):
            prog.update(task, completed=step,
                        description=f"[{CYAN}]loss={loss:.4f} "
                                    f"ppl={2.718**loss:.1f}[/{CYAN}]")
            log_lines.append(msg)

        from trainer import Trainer
        t = Trainer(
            bot.model,
            corpus_path=str(Path(__file__).parent / "data" / "corpus.txt"),
            weights_dir=str(Path(__file__).parent / "weights"),
            lr=3e-4, batch_size=16, seq_len=128,
        )
        t.prepare(bot.tokenizer)
        t.train(
            steps=steps, log_every=50, save_every=steps, progress_callback=cb
        )

    for line in log_lines[-3:]:
        console.print(f"  [{DIM}]{line}[/{DIM}]")
    console.print(f"[{GREEN}]✓ Training complete. Weights saved.[/{GREEN}]\n")


def main():
    console.clear()
    print_banner()

    # ── Init bot ─────────────────────────────────────────────────────────────
    bot = FinanceBot(verbose=False)

    console.print(f"[{DIM}]Initialising model...[/{DIM}]")

    train_steps = 300

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=35),
        TextColumn("{task.completed}/{task.total} steps"),
        console=console, transient=True,
    ) as prog:
        task = prog.add_task("Starting up...", total=train_steps)

        def cb(step, loss, _msg):
            prog.update(
                task, completed=step,
                description=(
                    f"[{CYAN}]Training  loss={loss:.4f}  "
                    f"ppl={2.718**loss:.1f}[/{CYAN}]"
                ),
            )

        status = bot.load_or_train(steps=train_steps, progress_callback=cb)

    console.print(f"[{GREEN}]✓ {status}[/{GREEN}]")
    console.print()

    # Tips
    console.print(f"[bold {BRAND}]Example queries:[/bold {BRAND}]")
    tips = [
        "[italic]'Explain the PE ratio and how to use it'[/italic]",
        "[italic]'What is the 4% rule for retirement?'[/italic]",
        "[italic]'search current 10-year Treasury yield'[/italic]",
        "[italic]'How does dollar cost averaging work?'[/italic]",
        "[italic]'search latest Federal Reserve rate decision'[/italic]",
    ]
    for tip in tips:
        console.print(f"  [{DIM}]•[/{DIM}] {tip}")
    console.print(
        f"\n  [{DIM}]Type[/{DIM}] "
        f"[bold {GREEN}]/help[/bold {GREEN}] "
        f"[{DIM}]for all commands[/{DIM}]\n"
    )

    # ── REPL ─────────────────────────────────────────────────────────────────
    while True:
        try:
            console.print(Rule(style=DIM))
            user_in = Prompt.ask(
                f"\n[bold {BLUE}]You[/bold {BLUE}]",
                console=console,
            ).strip()

            if not user_in:
                continue

            cmd = user_in.lower()

            if cmd in ("/exit", "/quit", "exit", "quit"):
                console.print(f"\n[{BRAND}]Goodbye.[/{BRAND}]\n")
                break

            elif cmd == "/help":
                print_help()

            elif cmd == "/reset":
                bot.reset()
                console.print(f"\n[{GREEN}]✓ History cleared.[/{GREEN}]\n")

            elif cmd == "/status":
                cfg = bot.model.config
                console.print(
                    f"\n[{DIM}]Model: [{BRAND}]{bot.model.parameter_count():,}"
                    f"[/{BRAND}] parameters\n"
                    f"  vocab={cfg['vocab_size']}  "
                    f"d_model={cfg['d_model']}  "
                    f"layers={cfg['n_layers']}  "
                    f"heads={cfg['n_heads']}  "
                    f"ctx={cfg['max_seq_len']}[/{DIM}]\n"
                )

            elif cmd.startswith("/train"):
                parts = cmd.split()
                n = int(parts[1]) if len(parts) > 1 else 200
                run_training(bot, n)

            elif cmd.startswith("/search "):
                query = user_in[8:].strip()
                console.print(
                    f"\n[{CYAN}]Searching: {query}...[/{CYAN}]"
                )
                from search import search_and_summarize
                results = search_and_summarize(query, max_results=5)
                console.print()
                console.print(Markdown(f"```\n{results}\n```"))
                console.print()

            else:
                # ── Generate response ─────────────────────────────────────
                console.print()
                console.rule(
                    f"[{BRAND}]DiamondHands LLM[/{BRAND}]", style=DIM
                )
                console.print()

                with console.status(
                    f"[{BRAND}]Thinking...[/{BRAND}]", spinner="dots"
                ):
                    response = bot.reply(user_in)

                console.print(Markdown(response))
                console.print()

        except KeyboardInterrupt:
            console.print(
                f"\n\n[{DIM}](Ctrl+C — type /exit to quit)[/{DIM}]\n"
            )
        except EOFError:
            console.print(f"\n[{BRAND}]Goodbye.[/{BRAND}]\n")
            break
        except Exception as e:
            console.print(f"\n[{RED}]Error: {e}[/{RED}]\n")
            import traceback
            console.print(f"[{DIM}]{traceback.format_exc()}[/{DIM}]")


if __name__ == "__main__":
    main()
