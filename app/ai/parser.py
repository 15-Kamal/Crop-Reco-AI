"""Natural-language field description -> structured soil/weather values.

LLM path: with_structured_output(ParsedSoil). Offline path: regular expressions.
"""
from __future__ import annotations

import logging
import re

from langchain_core.prompts import ChatPromptTemplate

from app.ai.llm import get_chat_model, llm_label, structured
from app.core.constants import FEATURES, RANGES
from app.schemas import ParsedSoil, ParseResult

log = logging.getLogger(__name__)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Extract soil and weather measurements from the farmer's text. Convert units if obvious "
               "(°F→°C). Only fill a field if its value is explicitly stated; otherwise leave it null. "
               "Never guess or infer missing values."),
    ("human", "{text}"),
])

NUM = r"(-?\d+(?:[.,]\d+)?)"
SEP = r"\s*(?:is|=|:|of|at|around|about|approx\.?|roughly)?\s*"
# (feature, [(regex, flags)]) - number follows keyword, or number+unit precedes keyword
PATTERNS: dict[str, list[tuple[str, int]]] = {
    "N": [(rf"\bnitrogen\b{SEP}{NUM}", re.I), (rf"\bN\b{SEP}{NUM}", 0)],
    "P": [(rf"\bphosph(?:orus|orous)\b{SEP}{NUM}", re.I), (rf"\bP\b{SEP}{NUM}", 0)],
    "K": [(rf"\bpotassium\b{SEP}{NUM}", re.I), (rf"\bK\b{SEP}{NUM}", 0)],
    "temperature": [(rf"\btemp(?:erature)?\b{SEP}{NUM}", re.I), (rf"{NUM}\s*(?:°|º|degrees?)(?:\s*c\b)?", re.I)],
    "humidity": [(rf"\bhumidity\b{SEP}{NUM}", re.I), (rf"{NUM}\s*%\s*(?:relative\s+)?humidity", re.I)],
    "ph": [(rf"\bph\b{SEP}{NUM}", re.I)],
    "rainfall": [(rf"\brain(?:fall)?\b{SEP}{NUM}", re.I), (rf"{NUM}\s*mm\b", re.I)],
}


def regex_extract(text: str) -> ParsedSoil:
    out: dict[str, float | None] = {}
    for feat, pats in PATTERNS.items():
        out[feat] = None
        for rx, flags in pats:
            m = re.search(rx, text, flags)
            if m:
                out[feat] = float(m.group(1).replace(",", "."))
                break
    return ParsedSoil(**out)


async def parse_text(text: str) -> ParseResult:
    llm = get_chat_model()
    values, by = None, "regex (offline)"
    if llm is not None:
        try:
            values = await (PROMPT | structured(llm, ParsedSoil)).ainvoke({"text": text})
            if isinstance(values, dict):
                values = ParsedSoil(**values)
            by = llm_label()
        except Exception as exc:
            log.warning("LLM parse failed (%s) -> regex", exc)
            by = "regex (LLM call failed)"
    if values is None:
        values = regex_extract(text)
    data = values.model_dump()
    missing = [f for f in FEATURES if data[f] is None]
    bad = [f for f in FEATURES if data[f] is not None and not (RANGES[f][0] <= data[f] <= RANGES[f][1])]
    return ParseResult(values=values, missing=missing, out_of_range=bad, generated_by=by)
