"""One-shot summary baseline: compress the whole transcript so far into B words in a single call.

Separates frequency bias in compression itself from its amplification across rewriting rounds:
the prompt is the rolling prompt with an empty memory and the full transcript up to t as the
"new meeting", so the only difference from rolling is the number of rewriting rounds.

Example:
  python scripts/run_oneshot.py --model Qwen/Qwen2.5-1.5B-Instruct --bank data/claims_city.json \
      --out results/oneshot/probes_city_Qwen2.5-1.5B-Instruct.jsonl
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memcollapse.generator import build_dialogue, load_bank, render_transcript  # noqa: E402
from memcollapse.llm import HFModel  # noqa: E402
from memcollapse.prompts import clip_words, update_messages  # noqa: E402
from memcollapse.runner import TOKENS_PER_WORD, probe_all, save_memories, save_records  # noqa: E402

CHECKPOINTS = (4, 8, 12, 16)


def oneshot_memories(model: HFModel, project: str, dialogues, budget: int,
                     batch_size: int) -> list[list[tuple[str, int]]]:
    """Per dialogue, a 16-slot history with one-shot summaries at the checkpoints ('' elsewhere)."""
    hist = [[("", 0)] * len(d.sessions) for d in dialogues]
    for t in CHECKPOINTS:
        msgs = [update_messages(project, "", render_transcript(d, t), budget) for d in dialogues]
        outs = model.generate(msgs, max_new_tokens=int(budget * TOKENS_PER_WORD) + 32,
                              batch_size=batch_size)
        for i, o in enumerate(outs):
            hist[i][t - 1] = clip_words(o, budget)
        logging.info("one-shot budget=%d t=%d done", budget, t)
    return hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--budgets", type=int, nargs="+", default=[80, 160])
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    bank = load_bank(args.bank)
    dialogues = [build_dialogue(bank, i, n_sessions=16, seed=0, schedule="spread")
                 for i in range(args.n)]
    model = HFModel(args.model, load_in_4bit=args.four_bit)
    out = Path(args.out)
    mem_out = out.with_name(out.name.replace("probes_", "memories_"))
    for p in (out, mem_out):
        p.unlink(missing_ok=True)
    for b in args.budgets:
        mems = oneshot_memories(model, bank.project, dialogues, b, args.batch_size)
        save_memories(dialogues, mems, "oneshot", b, args.model, mem_out)
        save_records(probe_all(model, bank, dialogues, mems, "oneshot", b, args.batch_size,
                               checkpoints=set(CHECKPOINTS)), out)


if __name__ == "__main__":
    main()
