import json
import shutil
from pathlib import Path

import typer

from rawsmith.pipeline.engine import Engine, Settings, load_profile
from rawsmith.pipeline.sheets import side_by_side_sheet
from rawsmith.pipeline.watcher import LABEL, launchd_plist
from rawsmith.pipeline.watcher import watch as run_watch

app = typer.Typer(add_completion=False, help="Turns RAW photos into finished, edited JPEGs in your own style.")


def _settings(profile, retouch, jpeg_quality, workers, skip_existing=False, dry_run=False):
    cfg = load_profile(profile)
    return Settings(
        profile=cfg,
        retouch=cfg["retouch"] if retouch is None else retouch,
        jpeg_quality=jpeg_quality or cfg["jpeg_quality"],
        workers=workers or cfg["workers"],
        skip_existing=skip_existing,
        dry_run=dry_run,
    )


def _progress(done, total):
    width = max(20, shutil.get_terminal_size((80, 20)).columns - 1)
    typer.echo(f"\r\x1b[2K{f'{done}/{total} frames'[:width]}", nl=False)


@app.command()
def process(
    input_dir: Path,
    output_dir: Path,
    profile: str = "recover_v1",
    retouch: float = typer.Option(None, min=0.0, max=1.0),
    jpeg_quality: int = typer.Option(None, min=1, max=100),
    workers: int = None,
    skip_existing: bool = False,
    dry_run: bool = False,
    contact_sheet: bool = False,
    mood: str = typer.Option(None, help="Force one look for the whole folder, or auto to pick per photo."),
    look: str = typer.Option(None, help="Creative .cube look on top, by name (configs/looks or ~/Documents/Photo Engine/looks)."),
    look_strength: float = typer.Option(None, min=0.0, max=1.5, help="Strength of the creative look."),
):
    settings = _settings(profile, retouch, jpeg_quality, workers, skip_existing, dry_run)
    if mood:
        settings.profile["mood"] = mood
    if look:
        settings.profile["creative_look"] = look
    if look_strength is not None:
        settings.profile["creative_strength"] = look_strength
    stats = Engine(settings).run(input_dir, output_dir, on_progress=_progress if not dry_run else None)
    typer.echo("")
    typer.echo(json.dumps({k: v for k, v in stats.items() if k != "jobs"}))
    if dry_run:
        for job in stats["jobs"]:
            typer.echo(job)
    if contact_sheet and not dry_run:
        path = side_by_side_sheet(input_dir, output_dir)
        typer.echo(f"contact sheet: {path}")


@app.command()
def setup():
    """Download the style model and the face and region models into weights/ and checkpoints/."""
    from rawsmith.setup_models import fetch_all

    fetch_all(typer.echo)


@app.command()
def watch(profile: str = "recover_v1", retouch: float = None, workers: int = None):
    run_watch(_settings(profile, retouch, None, workers, skip_existing=True))


@app.command()
def service_plist(profile: str = "recover_v1"):
    path = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
    typer.echo(launchd_plist(profile))
    typer.echo(f"Save to {path}, then: launchctl bootstrap gui/$(id -u) {path}", err=True)


if __name__ == "__main__":
    app()
