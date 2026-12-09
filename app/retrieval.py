from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from . import config, llm
from .kb import KB, norm, tokenize, unspace

BUTTON_PHRASES = (
    "실습 도중 어려운 부분이 있어요",
    "이 퀴즈를 푸는 데 힌트를",
    "학습자료의 내용을 요약해",
    "영상의 내용을 요약해",
    "이 코드를 설명해",
    "문제 의도를 자세히",
    "힌트를 알려주세요",
    "문제를 푸는 방법을",
)

REVIEW_PENALTY = 0.85


@dataclass
class Query:
    messages: List[dict]
    last_user: str
    text: str
    vec: Optional[np.ndarray] = None
    last_vec: Optional[np.ndarray] = None
    emb_text: str = ""

    @property
    def vecs(self):
        return None if self.last_vec is None else [self.last_vec]


def last_user_text(messages: List[dict]) -> str:
    for m in reversed(messages):
        if m["role"] == "user":
            return m["content"]
    return ""


def is_button_phrase(text: str) -> bool:
    t = text.strip()
    return any(t.startswith(p) for p in BUTTON_PHRASES) and len(t) < 60


def hangul_ratio(text: str) -> float:
    ko = len(re.findall(r"[가-힣]", text))
    en = len(re.findall(r"[A-Za-z]", text))
    return ko / (ko + en) if ko + en else 1.0


def build_query(messages: List[dict], candidate: Optional[str] = None) -> Query:
    users = [m["content"] for m in messages if m["role"] == "user"]
    last = users[-1] if users else ""
    prev = [u for u in users[:-1] if not is_button_phrase(u)][-4:]
    parts = [unspace(last), unspace(last)] + [unspace(u) for u in prev]
    if candidate:
        parts.append(candidate[:1500])
    emb_text = "\n".join(parts)
    if config.ASST_IN_QUERY > 0:
        asst = [m["content"] for m in messages if m["role"] == "assistant"][-config.ASST_IN_QUERY:]
        parts += [unspace(a[:600]) for a in asst]
    return Query(messages, last, "\n".join(parts), emb_text=emb_text)


async def embed_query(q: Query, kb: KB) -> None:
    if kb.emb is None or not config.USE_EMBEDDINGS:
        return
    try:
        v = np.array(await llm.embed([(q.emb_text or q.text)[:6000], q.last_user[:2000] or " "], timeout=6.0), dtype=np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
        q.vec, q.last_vec = v[0], v[1]
    except Exception:
        q.vec = q.last_vec = None


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def section_scores(kb: KB, q: Query, alpha_ko: Optional[float] = None, alpha_en: Optional[float] = None) -> np.ndarray:
    bm = kb.bm25.scores(tokenize(q.text))
    for i, sid in enumerate(kb.sec_ids):
        if "복습" in kb.sections[sid].title:
            bm[i] *= REVIEW_PENALTY
    score = _minmax(bm)
    if q.vec is not None and kb.emb is not None:
        sims = kb.emb @ q.vec
        best = {}
        for c, s in zip(kb.chunks, sims):
            best[c.sid] = max(best.get(c.sid, -1.0), float(s))
        em = _minmax(np.array([best.get(sid, -1.0) for sid in kb.sec_ids]))
        a_ko = config.EMB_ALPHA_KO if alpha_ko is None else alpha_ko
        a_en = config.EMB_ALPHA_EN if alpha_en is None else alpha_en
        alpha = a_en if hangul_ratio(q.last_user) < 0.3 else a_ko
        score = (1 - alpha) * score + alpha * em
    return score


def search(kb: KB, q: Query, top_sections: Optional[int] = None,
           alpha_ko: Optional[float] = None, alpha_en: Optional[float] = None) -> List[str]:
    top_sections = top_sections or config.TOP_SECTIONS
    if not kb.sec_ids or not q.text.strip():
        return []
    score = section_scores(kb, q, alpha_ko, alpha_en)
    order = np.argsort(-score)[:top_sections]
    return [kb.sec_ids[i] for i in order]


def cite_first(kb: KB, q: Query, sids: List[str]) -> List[str]:
    if not config.CITE_KEYWORD_FIRST or not sids:
        return sids
    top = search(kb, q, top_sections=1, alpha_ko=config.CITE_ALPHA_KO)
    if not top or top[0] == sids[0]:
        return sids
    return [top[0]] + [s for s in sids if s != top[0]][: len(sids) - 1]


def context_block(kb: KB, sids: List[str], max_chars: int = 6000, full: int = 3) -> str:
    parts = []
    for i, sid in enumerate(sids):
        sec = kb.sections.get(sid)
        if not sec:
            continue
        if i < full:
            parts.append(f'<section rank="{i + 1}" id="{sid}" title="{sec.title}">\n{sec.text[:max_chars]}\n</section>')
        else:
            parts.append(f'<section rank="{i + 1}" id="{sid}" title="{sec.title}" />')
    return "\n\n".join(parts)


def section_text(kb: KB, sid: str, max_chars: int = 6000) -> str:
    sec = kb.sections.get(sid)
    return f'<section id="{sid}" title="{sec.title}">\n{sec.text[:max_chars]}\n</section>' if sec else ""


def _bigrams(t: str) -> set:
    t = norm(t)
    return {t[i:i + 2] for i in range(len(t) - 1)}


def focus_chunk(kb: KB, q: "Query", sid: str) -> Optional[str]:
    idx = [i for i, c in enumerate(kb.chunks) if c.sid == sid and len(c.text) > 60]
    if len(idx) < 2:
        return None
    qg = _bigrams(q.last_user)
    best, best_s = None, -1.0
    for i in idx:
        text = kb.chunks[i].text
        cg = _bigrams(text)
        s = len(qg & cg) / (len(cg) ** 0.5 or 1.0)
        if q.last_vec is not None and kb.emb is not None:
            s += 0.5 * float(kb.emb[i] @ q.last_vec) * (len(qg) ** 0.5)
        if s > best_s:
            best, best_s = i, s
    return kb.chunks[best].text if best is not None else None
