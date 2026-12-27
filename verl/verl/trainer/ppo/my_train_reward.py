# 自定义训练奖励函数

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

try:
    from math_verify import parse as mv_parse
    from math_verify import verify as mv_verify
    HAS_MATH_VERIFY = True
except Exception:
    HAS_MATH_VERIFY = False


_BOXED_RE = re.compile(r"\\boxed\{", re.DOTALL)


def _normalize_text(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    s = s.replace("$", "")
    s = s.replace(",", "")
    s = s.replace(" ", "")
    s = s.replace("\n", "")
    if s.endswith("."):
        s = s[:-1]
    return s


def _extract_last_boxed_content(text: str) -> str:
    key = "\\boxed{"
    idx = text.rfind(key)
    if idx == -1:
        return ""

    i = idx + len(key)
    depth = 1
    out = []
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
            out.append(ch)
        else:
            out.append(ch)
        i += 1

    if depth != 0:
        return ""
    return "".join(out).strip()


def _has_boxed_at_end(text: str) -> bool:
    key = "\\boxed{"
    idx = text.rfind(key)
    if idx == -1:
        return False

    i = idx + len(key)
    depth = 1
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                # 只允许 boxed 后面跟空白字符
                suffix = text[i + 1 :].strip()
                return suffix == ""
        i += 1
    return False


def _trim_response_for_display(text: str) -> str:
    key = "\\boxed{"
    idx = text.rfind(key)
    if idx == -1:
        return text

    i = idx + len(key)
    depth = 1
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[: i + 1]
        i += 1
    return text


def _to_decimal(value: Any) -> Optional[Decimal]:
    s = _normalize_text(value)
    if not s:
        return None
    if "/" in s:
        num, den = s.split("/", 1)
        try:
            den_dec = Decimal(den)
            if den_dec == 0:
                return None
            return Decimal(num) / den_dec
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def _numeric_equal(a: Any, b: Any) -> bool:
    da = _to_decimal(a)
    db = _to_decimal(b)
    if da is None or db is None:
        return False
    return da == db


def _fallback_extract_answer(text: str) -> str:
    boxed = _extract_last_boxed_content(text)
    if boxed:
        return _normalize_text(boxed)

    nums = re.findall(r"-?\d+(?:/\d+)?(?:\.\d+)?", text)
    if nums:
        return _normalize_text(nums[-1])
    return _normalize_text(text)


def parse_answer(text: Any) -> Any:
    raw = _trim_response_for_display(str(text))
    if HAS_MATH_VERIFY:
        try:
            parsed = mv_parse(raw)
            if isinstance(parsed, (list, tuple)):
                if len(parsed) > 1 and parsed[1] not in ("", None):
                    return parsed[1]
                if len(parsed) > 0:
                    return parsed[0]
                return ""
            return parsed
        except Exception:
            pass
    return _fallback_extract_answer(raw)


def verify_answer(pred: Any, gold: Any) -> bool:
    # 注意顺序：官方 Math-Verify README 要求 verify(gold, answer)
    if HAS_MATH_VERIFY:
        try:
            if bool(mv_verify(gold, pred)):
                return True
        except Exception:
            pass

    if _numeric_equal(pred, gold):
        return True
    return _normalize_text(pred) == _normalize_text(gold)


def _gold_to_eval_form(gold_raw: Any) -> Any:
    g = str(gold_raw)
    if "\\boxed" in g:
        return parse_answer(g)
    return parse_answer(f"\\boxed{{{g}}}")


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """
    verl custom reward function signature:
    (data_source, solution_str, ground_truth, extra_info=None)
    """
    solution_str = "" if solution_str is None else str(solution_str)

    # 0.05 格式奖励：末尾正确输出 \boxed{...}
    format_bonus = 0.05 if _has_boxed_at_end(solution_str) else 0.0

    pred = parse_answer(solution_str)
    gold = _gold_to_eval_form(ground_truth)

    acc_reward = 1.0 if verify_answer(pred, gold) else 0.0

    return acc_reward + format_bonus