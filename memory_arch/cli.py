import argparse
from pathlib import Path

from memory_arch.calibration import calibrate
from memory_arch.config import MemoryConfig
from memory_arch.corpus import generate_issue_corpus
from memory_arch.evals import (
    eval_ablation,
    eval_all,
    eval_consolidation,
    eval_forgetting,
    eval_scaling,
    run_demo,
)
from memory_arch.pipeline import MemorySystem
from memory_arch.locomo import eval_locomo


def _cmd_calibrate() -> None:
    turns, _ = generate_issue_corpus(seed=42)
    mem = MemorySystem(MemoryConfig())
    try:
        for turn in turns:
            mem.ingest(turn.text, timestamp=turn.timestamp, salience=turn.salience)
        calibrate(mem, apply=True, verbose=True)
    finally:
        mem.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="memory_arch")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run interactive walkthrough of 3-tier memory and mechanisms")
    sub.add_parser("calibrate", help="Run data-driven threshold calibration and print derived values")

    p_cons = sub.add_parser("eval-consolidation", help="Generate results/consolidation.md")
    p_cons.add_argument("--out", default="results/consolidation.md")

    p_abl = sub.add_parser("eval-ablation", help="Generate results/ablation.md")
    p_abl.add_argument("--out", default="results/ablation.md")

    p_scl = sub.add_parser("eval-scaling", help="Generate results/scaling.md")
    p_scl.add_argument("--out", default="results/scaling.md")

    p_fgt = sub.add_parser("eval-forgetting", help="Generate results/forgetting.md")
    p_fgt.add_argument("--out", default="results/forgetting.md")

    p_all = sub.add_parser("eval-all", help="Generate all four evaluation markdown files under results/")
    p_all.add_argument("--dir", default="results")

    p_loc = sub.add_parser("eval-locomo", help="Generate results/locomo.md")
    p_loc.add_argument("--out", default="results/locomo.md")
    p_loc.add_argument("--data", default="data/locomo10.json")
    p_loc.add_argument("--k", type=int, default=5)
    p_loc.add_argument("--systems", nargs="+", default=None)

    args = parser.parse_args(argv)

    if args.command == "demo":
        run_demo()
    elif args.command == "calibrate":
        _cmd_calibrate()
    elif args.command == "eval-consolidation":
        res = eval_consolidation(Path(args.out))
        print(f"Wrote {args.out}: consolidation_enabled reduction={res['consolidation_enabled']['store_reduction']*100:.1f}%")
    elif args.command == "eval-ablation":
        rows = eval_ablation(Path(args.out))
        print(f"Wrote {args.out} ({len(rows)} configurations)")
    elif args.command == "eval-scaling":
        rows = eval_scaling(Path(args.out))
        print(f"Wrote {args.out} ({len(rows)} data points)")
    elif args.command == "eval-forgetting":
        eval_forgetting(Path(args.out))
        print(f"Wrote {args.out}")
    elif args.command == "eval-all":
        out_dir = Path(args.dir)
        eval_all(out_dir)
        print(f"Wrote all evaluation reports under {out_dir}/")
    elif args.command == "eval-locomo":
        rows = eval_locomo(Path(args.out), Path(args.data), k=args.k, systems=args.systems)
        print(f"Wrote {args.out} ({len(rows)} systems)")
    return 0
