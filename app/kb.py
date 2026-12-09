from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

from . import config, llm


@dataclass
class Section:
    sid: str
    subject: str
    title: str
    text: str


@dataclass
class Chunk:
    sid: str
    text: str


@dataclass
class KB:
    sections: Dict[str, Section] = field(default_factory=dict)
    chunks: List[Chunk] = field(default_factory=list)
    sec_ids: List[str] = field(default_factory=list)
    bm25: Optional["BM25"] = None
    emb: Optional[np.ndarray] = None
    names: Dict[str, Set[str]] = field(default_factory=dict)
    subject_texts: Dict[str, str] = field(default_factory=dict)
    squashed: str = ""


def _csv_to_text(path: Path) -> str:
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    except Exception:
        return ""
    if not rows:
        return ""
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in body:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _title_of(text: str, sid: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return re.sub(rf"^{re.escape(sid)}\s*", "", line[2:].strip())
    return sid


def load_sections(kb_dir: Path) -> Dict[str, Section]:
    sections: Dict[str, Section] = {}
    if not kb_dir.exists():
        return sections
    for md in sorted(kb_dir.rglob("*.md")):
        sid = md.stem
        text = md.read_text(encoding="utf-8", errors="ignore")
        tables = {t.name: _csv_to_text(t) for t in sorted(md.parent.glob(f"{sid}-table*.csv"))}
        used = set()

        def _inline(m: "re.Match") -> str:
            name = m.group(1)
            if name in tables:
                used.add(name)
                return "\n" + tables[name] + "\n"
            return m.group(0)

        text = re.sub(r"\(표:\s*([^)]+?\.csv)\)", _inline, text)
        for name, t in tables.items():
            if name not in used and t:
                text += f"\n\n[표 {name}]\n{t}"
        sections[sid] = Section(sid, md.parent.name, _title_of(text, sid), text)
    return sections


def chunk_section(sec: Section, max_chars: int = 2500) -> List[Chunk]:
    parts = re.split(r"\n(?=## )", sec.text)
    chunks: List[Chunk] = []
    head = f"[{sec.sid}] {sec.title}\n"
    for part in parts:
        part = part.strip()
        if not part:
            continue
        while len(part) > max_chars:
            cut = part.rfind("\n", 0, max_chars)
            cut = cut if cut > max_chars // 3 else max_chars
            chunks.append(Chunk(sec.sid, head + part[:cut]))
            part = part[cut:].strip()
        if part:
            chunks.append(Chunk(sec.sid, head + part))
    return chunks


def norm(s: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]+", "", s.lower())


_SPACED_HANGUL = re.compile(r"(?<![가-힣])((?:[가-힣]\s){1,6}[가-힣])(?![가-힣])")
_SPACED_LATIN = re.compile(r"(?<![A-Za-z])((?:[A-Za-z]\s){2,12}[A-Za-z])(?![A-Za-z])")


def unspace(s: str) -> str:
    s = _SPACED_HANGUL.sub(lambda m: m.group(1).replace(" ", ""), s)
    return _SPACED_LATIN.sub(lambda m: m.group(1).replace(" ", ""), s)


def tokenize(s: str) -> List[str]:
    s = unicodedata.normalize("NFKC", s).lower()
    toks = [w for w in re.findall(r"[0-9a-z_]+|[가-힣]+", s) if len(w) >= 2]
    squashed = re.sub(r"[^0-9a-z가-힣]+", "", s)
    for run in re.findall(r"[가-힣]+", squashed):
        toks += [run[i:i + 2] for i in range(len(run) - 1)]
    for run in re.findall(r"[0-9a-z]+", squashed):
        toks += [run[i:i + 3] for i in range(len(run) - 2)] if len(run) >= 3 else [run]
    return toks


class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.lens.mean()) if len(docs) else 1.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.inv: Dict[str, List[int]] = defaultdict(list)
        for i, tf in enumerate(self.tfs):
            for t in tf:
                self.inv[t].append(i)

    def scores(self, query: List[str]) -> np.ndarray:
        s = np.zeros(len(self.tfs))
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.inv[t]:
                f = self.tfs[i][t]
                s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        return s


_NAME_PATTERNS = [
    re.compile(r"^#{2,4}\s*(?:Q\.\s*)?(.+?)\s*$", re.M),
    re.compile(r"#\s*실습 번호:\s*\d+\s*(.+)$", re.M),
    re.compile(r"\*\*(.+?)\*\*"),
    re.compile(r"`([A-Za-z_][A-Za-z0-9_.]{3,})`"),
    re.compile(r"((?:다람쥐|다람|꿈틀|솔숲|별콩)\s?[가-힣]+(?:\s[가-힣]+)?)"),
]


def build_names(sections: Dict[str, Section]) -> Dict[str, Set[str]]:
    names: Dict[str, Set[str]] = defaultdict(set)
    for sec in sections.values():
        cands = [sec.title]
        for pat in _NAME_PATTERNS:
            cands += [m.group(1) for m in pat.finditer(sec.text)]
        for c in cands:
            c = re.sub(r"[?？!.。]+$", "", c.strip())
            n = norm(c)
            if 4 <= len(n) <= 40:
                names[n].add(sec.sid)
            m = re.match(r"실습 번호:\s*(\d+)", c)
            if m:
                names[f"실습{m.group(1)}"].add(sec.sid)
    return {n: s for n, s in names.items() if len(s) <= 3}


async def build(kb_dir: Path = None) -> KB:
    kb_dir = kb_dir or config.KB_DIR
    kb = build_sync(kb_dir)
    if config.USE_EMBEDDINGS and kb.chunks and config.EMBEDDING_BASE_URL:
        kb.emb = await embeddings_cached("kb", [c.text for c in kb.chunks])
    return kb


def build_sync(kb_dir: Path = None) -> KB:
    kb = KB()
    kb_dir = Path(kb_dir or config.KB_DIR)
    if kb_dir.name != "kb":
        raise RuntimeError(f"서버는 배포된 kb/ 폴더만 읽을 수 있습니다: {kb_dir}")
    kb.sections = load_sections(kb_dir)
    for sec in kb.sections.values():
        kb.chunks.extend(chunk_section(sec))
    kb.sec_ids = list(kb.sections)
    kb.bm25 = BM25([tokenize(kb.sections[sid].text) for sid in kb.sec_ids], k1=1.2, b=0.75)
    kb.names = build_names(kb.sections)
    by_subject: Dict[str, List[str]] = defaultdict(list)
    for sid in kb.sec_ids:
        by_subject[sid.split("-")[0]].append(f"<section id=\"{sid}\">\n{kb.sections[sid].text}\n</section>")
    kb.subject_texts = {k: "\n\n".join(v) for k, v in by_subject.items()}
    kb.squashed = norm(" ".join(kb.sections[sid].text for sid in kb.sec_ids))
    return kb


async def embeddings_cached(tag: str, texts: List[str]) -> np.ndarray:
    h = hashlib.sha256(json.dumps([config.EMBEDDING_MODEL, texts], ensure_ascii=False).encode()).hexdigest()[:16]
    path = config.CACHE_DIR / f"{tag}_emb_{h}.npy"
    if path.exists():
        return np.load(path)
    m = np.array(await llm.embed(texts), dtype=np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-8
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, m)
    return m
