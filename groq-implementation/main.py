#!/usr/bin/env -S /Users/ashwin/Desktop/GitHub/DiamondHands-AI/groq-implementation/.venv/bin/python3
"""
DiamondHands AI — Terminal Financial Advisor
Powered by Groq (Llama 3.3 70B, free tier) + live market data via yfinance
"""

import os
import sys
import json
from dotenv import load_dotenv

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.markdown import Markdown
from rich import box

from advisor import FinancialAdvisor, RateLimitError, MODEL_CHAIN

load_dotenv()

console = Console()

# ─────────────────────────────────────────────────────────────────────────────
# Theme
# ─────────────────────────────────────────────────────────────────────────────

BRAND_COLOR = "gold1"
ACCENT_COLOR = "green3"
DIM_COLOR = "grey50"
ERROR_COLOR = "red3"
TOOL_COLOR = "cyan3"
USER_COLOR = "dodger_blue2"

# ─────────────────────────────────────────────────────────────────────────────
# UI helpers
# ─────────────────────────────────────────────────────────────────────────────


def print_banner():
    banner = Text()
    banner.append("\n")
    lines = [
        "  ██████╗ ██╗ █████╗ ███╗   ███╗ ██████╗ ███╗   ██╗██████╗\n",
        "  ██╔══██╗██║██╔══██╗████╗ ████║██╔═══██╗████╗  ██║██╔══██╗\n",
        "  ██║  ██║██║███████║██╔████╔██║██║   ██║██╔██╗ ██║██║  ██║\n",
        "  ██║  ██║██║██╔══██║██║╚██╔╝██║██║   ██║██║╚██╗██║██║  ██║\n",
        "  ██████╔╝██║██║  ██║██║ ╚═╝ ██║╚██████╔╝██║ ╚████║██████╔╝\n",
        "  ╚═════╝ ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝ ╚═════╝ ╚═╝  ╚═══╝╚═════╝\n",
        "                                                              \n",
        "  ██╗  ██╗ █████╗ ███╗   ██╗██████╗ ███████╗               \n",
        "  ██║  ██║██╔══██╗████╗  ██║██╔══██╗██╔════╝               \n",
        "  ███████║███████║██╔██╗ ██║██║  ██║███████╗               \n",
        "  ██╔══██║██╔══██║██║╚██╗██║██║  ██║╚════██║               \n",
        "  ██║  ██║██║  ██║██║ ╚████║██████╔╝███████║               \n",
        "  ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝╚═════╝ ╚══════╝               \n",
    ]
    for line in lines:
        banner.append(line, style=f"bold {BRAND_COLOR}")
    console.print(banner)
    console.print(
        Panel.fit(
            f"[{DIM_COLOR}]AI financial advisor  •  Live market data  "
            f"•  Powered by Groq / Llama 3.3 70B (free)[/{DIM_COLOR}]",
            border_style=BRAND_COLOR,
            padding=(0, 2),
        )
    )
    console.print()


def print_help():
    table = Table(
        title="Available Commands",
        box=box.ROUNDED,
        border_style=BRAND_COLOR,
        header_style=f"bold {BRAND_COLOR}",
        padding=(0, 2),
    )
    table.add_column("Command", style=f"bold {ACCENT_COLOR}", width=18)
    table.add_column("Description", style="white")

    cmds = [
        ("/help", "Show this help menu"),
        ("/market", "Live overview of major indices & benchmarks"),
        ("/sectors", "Sector performance — 1D, 1M, YTD"),
        ("/model", "Show the currently active model"),
        ("/reset", "Clear conversation history and start fresh"),
        ("/history", "Show number of conversation turns"),
        ("/exit  or  /quit", "Exit DiamondHands AI"),
    ]
    for cmd, desc in cmds:
        table.add_row(cmd, desc)

    console.print()
    console.print(table)
    console.print(
        f"\n[{DIM_COLOR}]Or just ask anything — "
        "'Analyze NVDA', 'Build me a retirement plan', "
        f"'Compare AAPL vs MSFT vs GOOGL'[/{DIM_COLOR}]\n"
    )


def print_market_overview():
    console.print(
        f"\n[{BRAND_COLOR}]Fetching live market data...[/{BRAND_COLOR}]"
    )
    with console.status(
        f"[{TOOL_COLOR}]Pulling indices...[/{TOOL_COLOR}]"
    ):
        from tools import get_market_overview
        data = get_market_overview()

    market = data.get("market_overview", {})
    if not market:
        console.print(
            f"[{ERROR_COLOR}]Could not fetch market data.[/{ERROR_COLOR}]"
        )
        return

    table = Table(
        title=f"Market Overview — {data.get('timestamp', '')}",
        box=box.SIMPLE_HEAD,
        border_style=BRAND_COLOR,
        header_style=f"bold {BRAND_COLOR}",
        padding=(0, 2),
    )
    table.add_column("Instrument", style="bold white", min_width=28)
    table.add_column("Price", justify="right", style="white")
    table.add_column("Change", justify="right")
    table.add_column("Change %", justify="right")

    for name, vals in market.items():
        chg = vals["change"]
        chg_pct = vals["change_pct"]
        color = ACCENT_COLOR if chg >= 0 else ERROR_COLOR
        sign = "+" if chg >= 0 else ""
        table.add_row(
            name,
            f"{vals['price']:,.2f}",
            f"[{color}]{sign}{chg:,.2f}[/{color}]",
            f"[{color}]{sign}{chg_pct:.2f}%[/{color}]",
        )

    console.print()
    console.print(table)
    console.print()


def print_sector_performance():
    console.print(
        f"\n[{BRAND_COLOR}]Fetching sector performance...[/{BRAND_COLOR}]"
    )
    with console.status(
        f"[{TOOL_COLOR}]Loading sector ETFs...[/{TOOL_COLOR}]"
    ):
        from tools import get_sector_performance
        data = get_sector_performance()

    sectors = data.get("sector_performance", {})
    if not sectors:
        console.print(
            f"[{ERROR_COLOR}]Could not fetch sector data.[/{ERROR_COLOR}]"
        )
        return

    table = Table(
        title=f"GICS Sector Performance — {data.get('timestamp', '')}",
        box=box.SIMPLE_HEAD,
        border_style=BRAND_COLOR,
        header_style=f"bold {BRAND_COLOR}",
        padding=(0, 2),
    )
    table.add_column("Sector", style="bold white", min_width=34)
    table.add_column("Price", justify="right", style="white")
    table.add_column("1-Day %", justify="right")
    table.add_column("1-Month %", justify="right")
    table.add_column("YTD %", justify="right")

    def color_pct(val):
        color = ACCENT_COLOR if val >= 0 else ERROR_COLOR
        sign = "+" if val >= 0 else ""
        return f"[{color}]{sign}{val:.2f}%[/{color}]"

    for name, vals in sorted(
        sectors.items(),
        key=lambda x: x[1].get("ytd_pct", 0),
        reverse=True,
    ):
        table.add_row(
            name,
            f"{vals['price']:.2f}",
            color_pct(vals["1d_pct"]),
            color_pct(vals["1m_pct"]),
            color_pct(vals["ytd_pct"]),
        )

    console.print()
    console.print(table)
    console.print()


def show_ai_response(advisor: FinancialAdvisor, user_input: str):
    """Send a message to the advisor, render tool activity, display response."""
    model_label = f"[{DIM_COLOR}]{advisor.active_model}[/{DIM_COLOR}]"
    console.print()
    console.rule(
        f"[{BRAND_COLOR}]DiamondHands AI[/{BRAND_COLOR}]  {model_label}",
        style=DIM_COLOR,
    )
    console.print()

    response_text = ""
    tool_events = []

    with console.status(
        f"[{BRAND_COLOR}]Thinking...[/{BRAND_COLOR}]", spinner="dots"
    ):
        try:
            response_text, tool_events = advisor.chat(user_input)
        except RateLimitError:
            _print_quota_exhausted()
            return
        except Exception as err:
            console.print(
                f"[{ERROR_COLOR}]Error: {err}[/{ERROR_COLOR}]"
            )
            console.print()
            return

    # ── render events (tool calls + rate-limit waits) ─────────────────────
    tool_names_shown = set()
    for event, name, data in tool_events:
        if event == "rate_limit_wait":
            console.print(
                f"  [{BRAND_COLOR}]⏳ Rate limit on {name} "
                f"— waited {data}s, retrying...[/{BRAND_COLOR}]"
            )
        elif event == "start" and name not in tool_names_shown:
            tool_names_shown.add(name)
            args_preview = ", ".join(
                f"{k}={json.dumps(v)}" for k, v in data.items()
            )
            console.print(
                f"  [{TOOL_COLOR}]⚙  Tool:[/{TOOL_COLOR}] "
                f"[{DIM_COLOR}]{name}({args_preview})[/{DIM_COLOR}]"
            )
        elif event == "end" and name in tool_names_shown:
            console.print(
                f"  [{ACCENT_COLOR}]✓  {name}[/{ACCENT_COLOR}]"
            )

    if tool_names_shown:
        console.print()
        console.rule(style=DIM_COLOR)
        console.print()

    if response_text.strip():
        console.print(Markdown(response_text))

    console.print()


def _print_quota_exhausted():
    console.print(
        Panel(
            f"[bold {ERROR_COLOR}]All free-tier Groq models are "
            f"quota-exhausted.[/bold {ERROR_COLOR}]\n\n"
            "Free-tier daily limits reset at midnight UTC. Options:\n\n"
            "  1. [bold]Wait until tomorrow[/bold] — quotas reset daily\n"
            "  2. [bold]Add a payment method[/bold] to your Groq account "
            "for higher limits:\n"
            "     https://console.groq.com\n"
            "  3. [bold]Use a different API key[/bold] on a fresh Groq project\n\n"
            f"Models tried: {', '.join(MODEL_CHAIN)}",
            title="[bold]Quota Exhausted[/bold]",
            border_style=ERROR_COLOR,
            padding=(1, 2),
        )
    )
    console.print()


# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────

def get_api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key

    console.print(
        Panel(
            f"[bold {BRAND_COLOR}]No GROQ_API_KEY found.[/bold {BRAND_COLOR}]\n\n"
            "Get a [bold]free[/bold] API key (no credit card) at:\n"
            f"[{ACCENT_COLOR}]https://console.groq.com/keys[/{ACCENT_COLOR}]\n\n"
            "Then either:\n"
            f"  • Copy [{ACCENT_COLOR}].env.example[/{ACCENT_COLOR}] to "
            f"[{ACCENT_COLOR}].env[/{ACCENT_COLOR}] and paste your key\n"
            "  • Or export GROQ_API_KEY=<your-key> in your shell",
            title="[bold]API Key Required[/bold]",
            border_style=ERROR_COLOR,
            padding=(1, 2),
        )
    )
    console.print()
    key = Prompt.ask(
        f"[bold {BRAND_COLOR}]Paste your Groq API key[/bold {BRAND_COLOR}]"
    ).strip()
    if not key:
        console.print(
            f"[{ERROR_COLOR}]No key provided. Exiting.[/{ERROR_COLOR}]"
        )
        sys.exit(1)
    return key


def print_welcome_tips():
    tips = [
        "[italic]'Give me a deep analysis of NVDA'[/italic]",
        "[italic]'Analyze a 60/30/10 portfolio: SPY, AGG, GLD'[/italic]",
        "[italic]'I'm 32, have $80k saved, need $120k/yr in retirement'[/italic]",
        "[italic]'Run a DCF on Apple — FCF $100B, growing at 8%'[/italic]",
        "[italic]'Which sectors lead in a rate-cut environment?'[/italic]",
        "[italic]'Explain covered calls on my AAPL position'[/italic]",
    ]
    console.print(f"[bold {BRAND_COLOR}]Example queries:[/bold {BRAND_COLOR}]")
    for tip in tips:
        console.print(f"  [{DIM_COLOR}]•[/{DIM_COLOR}] {tip}")
    console.print(
        f"\n  [{DIM_COLOR}]Type[/{DIM_COLOR}] "
        f"[bold {ACCENT_COLOR}]/help[/bold {ACCENT_COLOR}] "
        f"[{DIM_COLOR}]for all commands[/{DIM_COLOR}]\n"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main REPL
# ─────────────────────────────────────────────────────────────────────────────

def main():
    console.clear()
    print_banner()

    api_key = get_api_key()

    console.print(
        f"[{DIM_COLOR}]Initializing DiamondHands AI...[/{DIM_COLOR}]"
    )
    try:
        advisor = FinancialAdvisor(api_key=api_key)
    except Exception as err:
        console.print(
            f"[{ERROR_COLOR}]Failed to initialize: {err}[/{ERROR_COLOR}]"
        )
        console.print(
            f"[{DIM_COLOR}]Check your API key and internet "
            f"connection.[/{DIM_COLOR}]"
        )
        sys.exit(1)

    console.print(
        f"[{ACCENT_COLOR}]✓ Connected to Groq  "
        f"[{DIM_COLOR}](model: {advisor.active_model})[/{DIM_COLOR}]"
        f"[/{ACCENT_COLOR}]"
    )
    console.print()
    print_welcome_tips()

    while True:
        try:
            console.print(Rule(style=DIM_COLOR))
            user_input = Prompt.ask(
                f"\n[bold {USER_COLOR}]You[/bold {USER_COLOR}]",
                console=console,
            ).strip()

            if not user_input:
                continue

            cmd = user_input.lower()

            if cmd in ("/exit", "/quit", "exit", "quit"):
                console.print(
                    f"\n[{BRAND_COLOR}]Goodbye. Stay Diamond.[/{BRAND_COLOR}]\n"
                )
                break

            elif cmd == "/help":
                print_help()

            elif cmd == "/market":
                print_market_overview()

            elif cmd == "/sectors":
                print_sector_performance()

            elif cmd == "/model":
                console.print(
                    f"\n[{DIM_COLOR}]Active model: "
                    f"[{ACCENT_COLOR}]{advisor.active_model}[/{ACCENT_COLOR}]"
                    f"[/{DIM_COLOR}]\n"
                )

            elif cmd == "/reset":
                advisor.reset_conversation()
                console.print(
                    f"\n[{ACCENT_COLOR}]✓ Conversation cleared.[/{ACCENT_COLOR}]\n"
                )

            elif cmd == "/history":
                turns = advisor.get_history_length()
                console.print(
                    f"\n[{DIM_COLOR}]"
                    f"[{ACCENT_COLOR}]{turns}[/{ACCENT_COLOR}] "
                    f"message(s) in history.[/{DIM_COLOR}]\n"
                )

            else:
                show_ai_response(advisor, user_input)

        except KeyboardInterrupt:
            console.print(
                f"\n\n[{DIM_COLOR}](Ctrl+C — type /exit to quit)"
                f"[/{DIM_COLOR}]\n"
            )
            continue

        except EOFError:
            console.print(
                f"\n[{BRAND_COLOR}]Goodbye. Stay Diamond.[/{BRAND_COLOR}]\n"
            )
            break

        except Exception as err:
            console.print(f"\n[{ERROR_COLOR}]Error: {err}[/{ERROR_COLOR}]")
            console.print(
                f"[{DIM_COLOR}]Try again or /reset to clear "
                f"the session.[/{DIM_COLOR}]\n"
            )


if __name__ == "__main__":
    main()
