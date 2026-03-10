"""Command-line interface for the mocap-hoi4d pipeline.

Usage
-----
    # Run full pipeline (default config + overrides)
    python -m mocap_hoi4d run video_path=assets/video.mp4 output_root=outputs/run1

    # Run with a custom YAML config
    python -m mocap_hoi4d run configs/my_run.yaml

    # Mix: YAML base + key=value overrides
    python -m mocap_hoi4d run configs/my_run.yaml coarse_align.depth_align.align_iters=200

    # Run specific stages
    python -m mocap_hoi4d run configs/my_run.yaml stages=[preprocessing,human_recon]

    # List available backends
    python -m mocap_hoi4d list-backends
"""

from __future__ import annotations

import sys

from omegaconf import OmegaConf


def main():
    args = sys.argv[1:]

    if not args or args[0] in ("-h", "--help"):
        _print_help()
        return

    command = args[0]
    rest = args[1:]

    if command == "run":
        _cmd_run(rest)
    elif command == "list-backends":
        _cmd_list_backends()
    elif command == "show-config":
        _cmd_show_config(rest)
    else:
        print(f"Unknown command: {command}")
        _print_help()
        sys.exit(1)


def _cmd_run(args: list[str]):
    """Handle the ``run`` command.

    Positional args are either:
      - A ``.yaml`` file path → used as the user config
      - A ``key=value`` pair → used as an omegaconf override

    Examples::

        python -m mocap_hoi4d run video_path=v.mp4 output_root=out/
        python -m mocap_hoi4d run my_config.yaml coarse_align.depth_align.align_iters=200
    """
    from .pipeline import load_config, run_pipeline

    config_path = None
    overrides: list[str] = []

    for a in args:
        if "=" in a:
            overrides.append(a)
        elif a.endswith((".yaml", ".yml")):
            config_path = a
        else:
            print(f"Warning: unrecognized argument {a!r}, treating as override")
            overrides.append(a)

    cfg = load_config(config_path=config_path, overrides=overrides)

    # Validate required fields
    if not cfg.video_path:
        print("Error: video_path is required. Set it via YAML or CLI override.")
        sys.exit(1)
    if not cfg.output_root:
        print("Error: output_root is required. Set it via YAML or CLI override.")
        sys.exit(1)

    print("=" * 60)
    print("mocap-hoi4d Pipeline v2.1  (omegaconf)")
    print("=" * 60)
    print(f"  Video:  {cfg.video_path}")
    print(f"  Output: {cfg.output_root}")
    print(f"  Stages: {cfg.get('stages') or 'all'}")
    print(f"  Backends:")
    print(f"    preprocessing: {cfg.preprocessing.backend}")
    print(f"    human_recon:   {cfg.human_recon.backend}")
    print(f"    object_recon:  {cfg.object_recon.backend}")
    print(f"    coarse_align:  {cfg.coarse_align.backend}")
    print(f"    contact_opt:   {cfg.contact_opt.backend}")
    print(f"    physical_sim:  {cfg.physical_sim.backend}")
    print("=" * 60)

    result = run_pipeline(cfg)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print("=" * 60)


def _cmd_show_config(args: list[str]):
    """Print the resolved config (useful for debugging)."""
    from .pipeline import load_config

    config_path = None
    overrides: list[str] = []

    for a in args:
        if "=" in a:
            overrides.append(a)
        elif a.endswith((".yaml", ".yml")):
            config_path = a
        else:
            overrides.append(a)

    cfg = load_config(config_path=config_path, overrides=overrides)
    print(OmegaConf.to_yaml(cfg, resolve=True))


def _cmd_list_backends():
    """Handle the ``list-backends`` command."""
    from .pipeline import _import_all_backends
    from .core.registry import list_impls

    _import_all_backends()
    impls = list_impls()

    defaults = {
        "preprocessing": "sam3_moge",
        "human_recon": "sam3d_mhr",
        "object_recon": "sam3d",
        "coarse_align": "depth_align",
        "contact_opt": "default",
        "physical_sim": "isaacgym",
    }

    print("Registered backends:")
    print("-" * 40)
    for stage, backends in sorted(impls.items()):
        print(f"  {stage}:")
        for name in backends:
            marker = " (default)" if defaults.get(stage) == name else ""
            print(f"    - {name}{marker}")
    print()


def _print_help():
    print("""
mocap-hoi4d — Modular HOI motion capture pipeline

Commands:
  run           Run the pipeline
  show-config   Print resolved configuration (for debugging)
  list-backends List all registered backends

Usage:
  python -m mocap_hoi4d run [config.yaml] [key=value ...]

Examples:
  # Minimal run
  python -m mocap_hoi4d run video_path=input.mp4 output_root=outputs/run1

  # With YAML config
  python -m mocap_hoi4d run configs/my_run.yaml

  # YAML + overrides
  python -m mocap_hoi4d run configs/my_run.yaml \\
      coarse_align.depth_align.align_iters=200 \\
      stages=[preprocessing,human_recon]

  # Show resolved config
  python -m mocap_hoi4d show-config configs/my_run.yaml device=cpu
""".strip())


if __name__ == "__main__":
    main()
