import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

NUMBER = re.compile(r'(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w|\.\d)')
CUE = re.compile(r'(?:####|final\s+answer\s*(?:is|:|=)?|(?:the\s+)?answer\s*(?:is|:|=))\s*\$?\s*([-\d,.]+)',re.I)
BOX = re.compile(r'\\boxed\{\s*\$?\s*([-\d,.]+)\s*\}')


def number(s):
    try:
        return Decimal(str(s).replace(',', '').strip())
    except InvalidOperation:
        return None


def score(response, question):
    if not response.strip(): return None, 'no_numeric_answer'
    paragraphs=[s.strip() for s in re.split(r'\n\s*\n',response) if s.strip()]
    final=paragraphs[-1]
    # Mark unsupported representations rather than silently misreading them.
    if re.search(r'\d\s*/\s*\d|\\frac\{|\d(?:\.\d+)?[eE][+-]?\d|(?<!\d)\.\d',final):
        return None, 'unsupported_numeric_format'
    requested=re.findall(r'how\s+(?:many|much)\s+(seconds?|minutes?|hours?|cents?|dollars?)',question,re.I)
    if requested:
        pairs=[('second','minute'),('second','hour'),('minute','hour'),('cent','dollar')]
        req=requested[-1].lower().rstrip('s')
        for a,b in pairs:
            other=b if req==a else a if req==b else None
            if other and re.search(r'\b'+other+r's?\b',final,re.I):
                return None,'unit_mismatch'
    cues=[number(m.group(1)) for pattern in [CUE,BOX] for m in pattern.finditer(final)]
    cues=[x for x in cues if x is not None]
    if cues:
        if len(set(cues))==1:
            last_cue=max((m for pattern in [CUE,BOX] for m in pattern.finditer(final)),key=lambda m:m.end())
            trailing=[number(x) for x in NUMBER.findall(final[last_cue.end():])]
            if any(x != cues[-1] for x in trailing):
                return None,'multiple_final_numbers'
            return cues[-1], 'explicit_answer_cue'
        return None,'conflicting_answer_cues'
    if '=' in final:
        rhs=final.rsplit('=',1)[-1]
        nums=[number(x) for x in NUMBER.findall(rhs)]
        if len(set(nums))==1 and nums and len(rhs)<100:
            return nums[0], 'final_equation_rhs'
    nums=[number(x) for x in NUMBER.findall(final)]
    if not nums:
        return None,'no_numeric_answer'
    if len(set(nums))==1:
        return nums[-1],'single_value_final_paragraph'
    return None,'multiple_final_numbers'


