from __future__ import annotations

import re
import unicodedata


def clean_vietnamese_text(text: str) -> str:
    """Normalize Vietnamese article text without removing financial punctuation."""

    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\ufeff", " ").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_candidate_event_sentences(text: str) -> list[str]:
    """Keep sentences/paragraphs likely containing corporate action events."""

    keywords = [
        "cổ tức",
        "chốt quyền",
        "ngày giao dịch không hưởng quyền",
        "ngày đăng ký cuối cùng",
        "quyền mua",
        "phát hành thêm",
        "chào bán",
        "tỷ lệ",
        "thanh toán",
        "mã ",
    ]
    parts = re.split(r"(?<=[.!?。])\s+|\n+", text)
    out: list[str] = []
    for part in parts:
        candidate = part.strip()
        if len(candidate) < 20:
            continue
        low = candidate.lower()
        if any(keyword in low for keyword in keywords):
            out.append(candidate)
    return out
