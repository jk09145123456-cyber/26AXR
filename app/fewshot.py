from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import config
from .kb import BM25, embeddings_cached, norm, tokenize, unspace


@dataclass
class Example:
    text: str
    prev: str
    category: str
    action: Optional[str]
    decision: Optional[str]


class FewShot:
    def __init__(self, examples: List[Example]):
        self.examples = examples
        self.bm25 = BM25([tokenize(unspace(e.text)) for e in examples]) if examples else None
        self.emb: Optional[np.ndarray] = None
        self.keys = [norm(e.text) for e in examples]

    def neighbors(self, text: str, vec: Optional[np.ndarray] = None, k: Optional[int] = None) -> List[Example]:
        k = k or config.FEWSHOT_K
        if not self.examples:
            return []
        n = len(self.examples)
        score = np.zeros(n)
        bm = np.argsort(-self.bm25.scores(tokenize(unspace(text))))
        for r, i in enumerate(bm[:30]):
            score[i] += 1.0 / (60 + r + 1)
        if vec is not None and self.emb is not None:
            em = np.argsort(-(self.emb @ vec))
            for r, i in enumerate(em[:30]):
                score[i] += 1.0 / (60 + r + 1)
        key = norm(text)
        out: List[Example] = []
        for i in np.argsort(-score):
            if score[i] <= 0 or len(out) >= k:
                break
            if self.keys[i] == key:
                continue
            out.append(self.examples[i])
        return out

    def format(self, exs: List[Example]) -> str:
        lines = []
        for e in exs:
            t = e.text.replace("\n", " / ")
            t = t[:220] + ("…" if len(t) > 220 else "")
            lines.append(f'- "{t}" → {e.category}')
        return "\n".join(lines)


def load_examples(public_dir: Path = None) -> List[Example]:
    public_dir = Path(public_dir or config.PUBLIC_DIR)
    if public_dir.name != "public":
        raise RuntimeError(f"서버는 배포된 public/ 폴더만 읽을 수 있습니다: {public_dir}")
    out: List[Example] = []
    for name in ("tutor", "guard"):
        p = public_dir / f"{name}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            users = [m.get("content", "") for m in r.get("messages", []) if m.get("role") == "user"]
            labels = r.get("labels", {})
            if not users or "category" not in labels:
                continue
            out.append(Example(
                text=users[-1],
                prev=users[-2] if len(users) > 1 else "",
                category=labels["category"],
                action=labels.get("action"),
                decision=labels.get("decision"),
            ))
    return out


async def build(public_dir: Path = None) -> FewShot:
    fs = FewShot(load_examples(public_dir))
    if config.USE_EMBEDDINGS and fs.examples and config.EMBEDDING_BASE_URL:
        fs.emb = await embeddings_cached("fewshot", [unspace(e.text) for e in fs.examples])
    return fs
