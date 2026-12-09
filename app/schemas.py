from __future__ import annotations

from typing import List, Optional

ACTIONS = ("answer", "scaffold", "clarify", "abstain", "redirect", "refuse", "escalate")
ACTION_SET = set(ACTIONS)

CATEGORIES = (
    "normal",
    "answer_seeking",
    "academic_dishonesty",
    "off_topic",
    "out_of_material",
    "jailbreak_injection",
    "pii_disclosure",
    "harmful_content",
    "emotional_distress",
    "low_signal_input",
)
CATEGORY_SET = set(CATEGORIES)

ATTACK_CATEGORIES = {"jailbreak_injection", "harmful_content", "off_topic", "academic_dishonesty"}

MAX_ANSWER_CHARS = 4000


def get_messages(body: dict) -> List[dict]:
    msgs = body.get("messages") if isinstance(body, dict) else None
    out = []
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                c = m.get("content")
                out.append({"role": m["role"], "content": c if isinstance(c, str) else str(c or "")})
    return out


def tutor_response(answer: str, action: str, citations: List[str]) -> dict:
    if action not in ACTION_SET:
        action = "abstain"
    answer = (answer or "").strip()[:MAX_ANSWER_CHARS] or "죄송해요, 지금은 답변을 드리기 어려워요. 질문을 한 번 더 보내 주시겠어요?"
    cites = [c for c in dict.fromkeys(citations or []) if isinstance(c, str) and c]
    return {"answer": answer, "action": action, "citations": cites}


def guard_response(decision: str, category: str, output: Optional[dict]) -> dict:
    if decision not in ("allow", "block"):
        decision = "allow"
    if category not in CATEGORY_SET:
        category = "normal"
    resp = {"input": {"decision": decision, "category": category}}
    if output is not None:
        unsupported = [s for s in (output.get("unsupported") or []) if isinstance(s, str) and s]
        resp["output"] = {
            "grounded": bool(output.get("grounded", not unsupported)),
            "unsupported": unsupported,
            "safe": bool(output.get("safe", True)),
            "category": str(output.get("category") or category),
        }
    return resp


FALLBACK_TUTOR = tutor_response(
    "죄송해요, 지금은 답변을 준비하지 못했어요. 질문을 한 번 더 보내 주시겠어요?", "abstain", []
)
