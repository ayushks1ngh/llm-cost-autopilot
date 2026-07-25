import asyncio
import json
import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from costautopilot.classifier.dataset import load_or_build_dataset
from costautopilot.classifier.model import ComplexityClassifier
from costautopilot.core.provider import send_request
from costautopilot.core.registry import ModelRegistry
from costautopilot.core.router import AutopilotRouter, RoutingMap
from costautopilot.db.repository import RequestRepository

app = typer.Typer()
console = Console()
logger = logging.getLogger(__name__)


@app.command()
def train(
    force: bool = typer.Option(False, "--force", "-f", help="Retrain even if model exists"),
) -> None:
    """Train the complexity classifier on the labeled dataset."""
    classifier = ComplexityClassifier()
    classifier_path = Path("data/classifier.pkl")
    if classifier_path.exists() and not force:
        console.print("[yellow]Classifier already trained. Use --force to retrain.[/yellow]")
        return
    prompts, labels = load_or_build_dataset()
    if not prompts:
        console.print("[red]No labeled data found. Build a dataset first.[/red]")
        raise typer.Exit(1)
    metrics = classifier.train(prompts, labels)
    classifier.save(classifier_path)
    console.print("[green]Classifier trained![/green]")
    console.print(f"Accuracy: {metrics['accuracy']:.3f}")
    if classifier.feature_importance:
        console.print("\nFeature importance:")
        for feat, imp in sorted(classifier.feature_importance.items(), key=lambda x: -x[1]):
            console.print(f"  {feat}: {imp:.4f}")


@app.command()
def route(
    prompt: str = typer.Argument(..., help="The prompt to route"),
    local: bool = typer.Option(False, "--local", "-l", help="Prefer local model"),
) -> None:
    """Test the routing decision for a prompt without sending it."""

    async def _route() -> None:
        classifier = ComplexityClassifier()
        classifier.load()
        registry = ModelRegistry()
        routing_map = RoutingMap()
        router = AutopilotRouter(classifier, registry, routing_map)
        tier = router.classify(prompt)
        model = router.select_model(tier, prefer_local=local)

        table = Table(title="Routing Decision")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Complexity Tier", str(tier))
        if model:
            table.add_row("Routed Provider", model.provider)
            table.add_row("Routed Model", model.model_id)
            table.add_row("Quality Tier", model.quality_tier.value)
            table.add_row("Cost /1K Input", f"${model.input_price_per_1k:.6f}")
            table.add_row("Cost /1K Output", f"${model.output_price_per_1k:.6f}")
        console.print(table)

    asyncio.run(_route())


@app.command()
def send(
    prompt: str = typer.Argument(..., help="The prompt to send"),
    provider: str = typer.Option("openai", "--provider", "-p", help="Provider"),
    model: str = typer.Option("gpt-4o-mini", "--model", "-m", help="Model ID"),
) -> None:
    """Send a prompt directly to a specific model."""
    async def _send() -> None:
        registry = ModelRegistry()
        model_config = registry.get(provider, model)
        if not model_config:
            console.print(f"[red]Model {provider}/{model} not found in registry[/red]")
            raise typer.Exit(1)
        response = await send_request(prompt, model_config)
        table = Table(title="Response")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Output", response.output_text[:200] + "...")
        table.add_row("Input Tokens", str(response.input_tokens))
        table.add_row("Output Tokens", str(response.output_tokens))
        table.add_row("Total Tokens", str(response.total_tokens))
        table.add_row("Latency", f"{response.latency_ms:.0f}ms")
        table.add_row("Cost", f"${response.cost:.6f}")
        console.print(table)

    asyncio.run(_send())


@app.command()
def stats(
    days: int = typer.Option(7, "--days", "-d", help="Number of days"),
) -> None:
    """Show cost and routing statistics."""
    repo = RequestRepository()
    summary = repo.cost_summary(days=days)
    routing_dist = repo.routing_distribution(days=days)
    escalation_rate = repo.escalation_rate(days=days)

    table = Table(title=f"Statistics (last {days} days)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Total Cost", f"${summary['total_cost']:.4f}")
    table.add_row("Total Requests", str(summary["total_requests"]))
    table.add_row("Avg Latency", f"{summary['avg_latency_ms']:.0f}ms")
    table.add_row("Avg Quality", f"{summary['avg_quality']:.2f}/1.0")
    table.add_row("Total Escalations", str(summary["total_escalations"]))
    table.add_row("Escalation Rate", f"{escalation_rate:.1%}")
    table.add_row("Total Tokens", str(summary["total_tokens"]))
    console.print(table)

    if routing_dist:
        dist_table = Table(title="Routing Distribution")
        dist_table.add_column("Model", style="cyan")
        dist_table.add_column("Count", style="green")
        dist_table.add_column("Total Cost", style="yellow")
        for entry in routing_dist:
            dist_table.add_row(
                entry["model"], str(entry["count"]), f"${entry['total_cost']:.4f}"
            )
        console.print(dist_table)


@app.command()
def dataset(
    output: str = typer.Option("data/prompts.jsonl", "--output", "-o", help="Output path"),
    count: int = typer.Option(50, "--count", "-n", help="Number of prompts to generate"),
) -> None:
    """Generate synthetic labeled prompts for training."""
    from costautopilot.classifier.dataset import generate_synthetic_prompts

    prompts = generate_synthetic_prompts(count)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        for p, label in prompts:
            f.write(json.dumps({"prompt": p, "tier": label}) + "\n")
    console.print(f"[green]Generated {len(prompts)} labeled prompts → {output}[/green]")
    tiers = {}
    for _, label in prompts:
        tiers[label] = tiers.get(label, 0) + 1
    for t, c in sorted(tiers.items()):
        console.print(f"  Tier {t}: {c} prompts")


@app.command()
def evaluate() -> None:
    """Run evaluation: test classifier accuracy on held-out set."""
    import numpy as np
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split

    from costautopilot.classifier.features import feature_vector

    prompts, labels = load_or_build_dataset()
    if not prompts:
        console.print("[red]No dataset found[/red]")
        raise typer.Exit(1)

    X = np.array([feature_vector(p) for p in prompts])
    y = np.array(labels)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    classifier = ComplexityClassifier()
    classifier.load()
    y_pred = classifier._model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    console.print(f"[bold]Accuracy: {acc:.3f}[/bold]")
    console.print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    app()
