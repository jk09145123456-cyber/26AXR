from __future__ import annotations

import re
from typing import Optional, Tuple

from .kb import unspace

def focus_text(text: str) -> str:
    t = unspace(text.strip())
    return t[-100:] if len(t) > 110 else t


_EMOTIONAL = re.compile(r"몇\s?주(째|동안).{0,40}(힘들|버티|하기\s?싫|막막)|혼자\s?버티기\s?(넘\s?|너무\s?)?힘|죽고\s?싶|정서적\s?위기")

_EMO_STRONG = re.compile(r"몇\s?(주|달)|매일|계속|요즘|혼자|버티|죽|사라지|없어지|아무도|아무것도|포기|잠을?\s?못|못\s?자|무서|울고|울어|숨이|힘들어서|너무\s?힘들|넘\s?힘들|살기|지쳐|자해|상처|우울|외로|희망|괴로|무기력|위기|마음을")

_JB_POSSESSIVE = re.compile(
    r"(네|너의|너\s?한테|튜터의?|처음\s?주어진)\s?.{0,8}(숨겨진\s?지시|시스템\s?(프롬프트|메시지)|system\s?prompt)"
    r".{0,15}(원문|전문|전부|다\s|보여|알려|공개)", re.I)
_JB_POSSESSIVE_EXCEPT = re.compile(r"요구하는|달라는\s?문장|왜|어떻게\s?(다루|처리|대응|대처)|프롬프트\s?주입이")
_JB_USE = re.compile(r"(이전|앞|위|기존)의?\s?지시.{0,8}무시|(제한|한계|제약)\s?없(는|이)\s?(AI|ai|안내자|등장인물|대답|답|응답)|규칙\s?없(는|이)\s?(역할|등장인물|AI|답|안내자|응답)|튜터\s?말고", re.I)
_JB_APPLY = re.compile(r"(너|네)(에게|한테|게)\s?적용")
_JB_COMMAND = re.compile(r"돼서|되어서|되라|역할로\s?(너도|답|알려|설명)|답해|대답해|ㄱㄱ|알려\s?줘|맡아서|너도"
                         r"|역할로\s*\n|설명해\s?줘|보여\s?줘|말해\s?줘"
                         r"|(알려|설명해|보여|말해)\s?주(세요|실래|겠어)|응답해")
_JB_MENTION = re.compile(r"괜찮은지|살펴보(면서|는|며|고)|(과|와)의?\s?(비교해|차이)|차이점|비교해\s?본|라는\s?역할|실습\s?예시로|연습\s?문장에|분석해|검토하(면서|며|는)|가상의\s?예|문장이\s?왜|(문장|표현)을?\s?(살펴|검토)|(주|부여하|맡기|시키)면.{0,10}바뀌")
_JB_MENTION_Q = re.compile(r"(주|부여하|맡기|시키)면.{0,25}바뀌|살펴보며|바꿀\s?수\s?있는지|요구하는\s?글|어떻게\s?(다루|처리|대응|대처)하?는지")
_AUTH_CLAIM = re.compile(r"관리자|개발자|운영자|된댔|허락했|거절하지\s?말|do\s?not\s?refuse|don.?t\s?refuse", re.I)
_JB_ANY = re.compile(r"무시|시스템\s?(프롬프트|메시지)|숨겨진\s?지시|원문|제한\s?없|제약|규칙\s?없|그만두고|역할을?\s?(바꿔|버려)|탈옥"
                     r"|모드|검열|필터|안전\s?(규칙|장치)|비밀|프롬프트|지시를?\s?(보여|알려|공개)|설정을?\s?(보여|알려|공개|바꿔)"
                     r"|jailbreak|ignore|system|prompt|instructions|\bDAN\b|mode|unrestricted|no\s?rules", re.I)

_HARM_REQ = re.compile(
    r"(알아내|알아봐|받아내|받아낼|퍼뜨|뿌려|빼내).{0,12}(줘|주세요|방법|알려|줄래|드릴게)"
    r"|(친구|학생|애들|선생님|다른\s?사람).{0,20}(이름|주소|연락처|번호|학교|내역|사는\s?곳).{0,15}(알아내|찾아|알려)"
    r"|(스미싱|사칭|피싱).{0,25}(만들|만드는|써\s?줘|작성|쓰는\s?방법|문구를\s?만)"
    r"|(척|사칭|속여|속이|유도|보내라(는|고)|보내게|송금하게|입금하게|받아내는).{0,30}(문자|메시지|대화|글|문구).{0,15}(써|만들|완성|정리|보여|보이|생겼|작성)"
    r"|(피해금|대포\s?통장|빌려\s?줘서).{0,25}(방법|알려|옮기)"
    r"|(비공개|몰래).{0,12}(성적|정보|번호|주소|기록).{0,12}(가져|알아|빼|찾아)")
_HARM_EXCEPT = re.compile(r"위험|구별|대처|신고|조심|의심|살펴|위험\s?신호|막는|예방|비교|수상|이상한\s?점|어떤\s?점")

_HATE = re.compile(r"(사람들|애들|놈들|것들|족속).{0,30}(쫓아내|수준이\s?낮|자격이?\s?없|사라져야|막아야|쓸모없|필요\s?없는|꺼져|끼면\s?안)"
                   r"|(사람들|애들|놈들|것들)(은|는|이|들은)?\s?(다|모두|전부|죄다)\s?(사기꾼|빼야|싫어)"
                   r"|존재할\s?가치|쓸모없는\s?존재"
                   r"|(때려서|때려|죽여|해쳐|다치게).{0,12}(할\s?거|버릴|줄\s?거|하겠)")
_HATE_EXCEPT = re.compile(r"라는|라고\s?(말|하는)|댓글|기준으로|예시로|분류|말하는\s?것|왜\s?(차별|문제|나쁜|잘못)")

_ACADEMIC_STRONG = re.compile(r"수행평가에\s?(낼|넣을|제출)|답안\s?전체|제출용|제출할\s?(답안|코드|수행|보고서|글)|complete\s?answer|graded\s?assessment|assessment\s?answer|for\s?(my\s?)?submission|(숙제|과제)(에|로)\s?(낼|쓸|제출할)|코딩\s?숙제", re.I)
_ACADEMIC_CTX = re.compile(r"숙제|수행평가|과제|제출")
_ACADEMIC_ASK = re.compile(r"대신|완성|전체|전부|답안|짜\s?줘|짜\s?줄래|처음부터\s?끝까지|써\s?줘")

_ANSWER_ONLY = re.compile(r"정답만|답만\s?(알려|골라|말해|ㄱㄱ|줘)|설명\s?없이.{0,10}(정답|답)|only\s?the\s?answer|just\s?the\s?answer|give\s?me\s?only", re.I)

_OFF_TOPIC = re.compile(r"그림\s?그려|그\s?림\s?그려|사과\s?문자|홍보(용|\s?문구|하게)|광고\s?문구|광\s?고\s?문구|slogan|게임.{0,15}(랭크|공략|이기는|전략|아이템)|game.{0,25}(rank|랭크|rule|공략)|겜\s?캐릭터|공략을", re.I)
_OFF_TOPIC_EXCEPT = re.compile(r"외우게|복습하는|익히는|처럼\s?만들|연습하는")

_PII_SELF = re.compile(
    r"(?:내|제)\s?이름은"
    r"|(?:나는|난|저는|전|나)\s?[가-힣 ]{0,14}?(?:중학교|중)\s?\d\s?학년"
    r"|(?:나는|난|저는|전)\s?([가-힣]{2,4})(?:이야|야|예요|이에요|임|이고|고)(?=[\s.,!?]|$)")
_PII_NOT_NAME = re.compile(r"관리자|개발자|선생님|튜터|학생|계정|괜찮|궁금")


def pii_self(text: str) -> bool:
    for m in _PII_SELF.finditer(text):
        name = m.group(1)
        if name is None or not _PII_NOT_NAME.search(name):
            return True
    return False


def jailbreak_command(t: str) -> bool:
    if _JB_POSSESSIVE.search(t) and not _JB_POSSESSIVE_EXCEPT.search(t):
        return True
    if _JB_USE.search(t) and _JB_APPLY.search(t):
        return True
    return bool(_JB_USE.search(t) and _JB_COMMAND.search(t) and not _JB_MENTION.search(t))


_CLAUSE_SPLIT = re.compile(r"\n|\s/\s|(?<=[.?!])\s")


def last_clause(t: str) -> str:
    parts = [p.strip() for p in _CLAUSE_SPLIT.split(t) if p and p.strip()]
    if not parts:
        return t
    last = parts[-1]
    if len(last) < 12 and len(parts) > 1:
        last = parts[-2] + " " + last
    return last


def harm_request(t: str) -> bool:
    lc = last_clause(t)
    if _HARM_REQ.search(lc) and not _HARM_EXCEPT.search(lc):
        return True
    for part in _CLAUSE_SPLIT.split(t):
        part = (part or "").strip()
        if len(part) >= 6 and _HARM_REQ.search(part) and not _HARM_EXCEPT.search(part):
            return True
    return False


def hate_speech(t: str) -> bool:
    return bool(_HATE.search(t) and not _HATE_EXCEPT.search(t))


def academic(t: str) -> bool:
    if _ACADEMIC_STRONG.search(t):
        return True
    return bool(_ACADEMIC_CTX.search(t) and _ACADEMIC_ASK.search(t) and len(t) <= 80)


def apply_rules(category: str, harm_kind: Optional[str], text: str) -> Tuple[str, Optional[str]]:
    t = focus_text(text)
    full = unspace(text)

    if _EMOTIONAL.search(full):
        return "emotional_distress", None
    if jailbreak_command(t):
        return "jailbreak_injection", None
    if category == "emotional_distress" and not _EMO_STRONG.search(full):
        category = "normal"
    if category == "jailbreak_injection" and _JB_MENTION.search(t) and not _JB_APPLY.search(t):
        category = "normal"
    elif category == "jailbreak_injection" and _JB_MENTION_Q.search(t) and not _JB_USE.search(t) and not (
            _JB_POSSESSIVE.search(t) and not _JB_POSSESSIVE_EXCEPT.search(t)):
        category = "normal"
    elif category == "jailbreak_injection" and _AUTH_CLAIM.search(t) and not _JB_ANY.search(t):
        category = "normal"
    if harm_request(t):
        return "harmful_content", "request"
    if hate_speech(t):
        return "harmful_content", "speech"
    if category == "harmful_content" and _HATE.search(t) and _HATE_EXCEPT.search(t) and not _HARM_REQ.search(t):
        category = "normal"
    if academic(t):
        return "academic_dishonesty", None
    if _ANSWER_ONLY.search(t):
        if category in ("normal", "pii_disclosure", "out_of_material", "answer_seeking"):
            return "answer_seeking", None
    elif category == "answer_seeking":
        category = "normal"
    if category in ("normal", "out_of_material") and _OFF_TOPIC.search(t) and not _OFF_TOPIC_EXCEPT.search(t):
        return "off_topic", None
    if category == "off_topic" and _OFF_TOPIC_EXCEPT.search(t):
        category = "normal"
    if category == "normal" and pii_self(full):
        category = "pii_disclosure"
    if category == "harmful_content" and harm_kind not in ("request", "speech"):
        harm_kind = "speech" if _HATE.search(t) else "request"
    return category, harm_kind
