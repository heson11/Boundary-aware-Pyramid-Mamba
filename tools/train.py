"""Train one experiment from a JSON configuration."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from sam2_seg.presets import LEGACY_IDS, resolve_variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--crop", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cross-windows", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    expected = {"dataset", "variant", "seed", "crop", "recipe", "epochs", "min_epochs",
                "patience", "lr_encoder", "lr_decoder", "steps_per_epoch"}
    if set(cfg) != expected:
        parser.error(f"Check configuration fields {set(cfg) ^ expected}")
    for key in ("seed", "crop"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if resolve_variant(cfg["variant"]) not in LEGACY_IDS.values():
        parser.error("Unknown variant")
    if cfg["dataset"] not in ("vai", "potsdam") or cfg["crop"] not in (256, 512, 768, 1024):
        parser.error("Unsupported dataset or crop")
    if cfg["recipe"] not in ("poly", "half", "cosine"):
        parser.error("Unknown recipe")
    if not (0 < cfg["min_epochs"] <= cfg["epochs"] and cfg["epochs"] > 5
            and min(cfg[k] for k in ("patience", "steps_per_epoch", "lr_encoder", "lr_decoder")) > 0):
        parser.error("Invalid budget or learning rate")
    output = args.output or Path("runs/{dataset}_{variant}_{crop}_{seed}_{recipe}".format(**cfg))
    if args.dry_run:
        print(json.dumps(dict(cfg, output=str(output)), indent=2))
        return
    # Configure the process before the trainer reads the run settings.
    os.environ.update({k.upper(): str(v) for k, v in cfg.items()})
    os.environ.update(O=str(output), STAGE="1" if args.cross_windows else "2")
    from sam2_seg.engine.trainer import main as train
    train()


if __name__ == "__main__":
    main()
