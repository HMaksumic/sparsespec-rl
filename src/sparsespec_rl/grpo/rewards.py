"""S3R-style binary correctness for completed DAPO math rollouts.

The paper scores truncated/missing-answer outputs as incorrect. We retain that
rule without its separate soft overlong penalty. DAPO's numeric final answers
are compared exactly after normalization; this is not a general symbolic grader.
"""

from fractions import Fraction
import re
import unicodedata

DAPO_SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'
ANSWER_LINE = re.compile(r"^\s*answer\s*:\s*([^\n]+)$", re.IGNORECASE | re.MULTILINE)
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"


def extract_answer(text):
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return None
    if '###Response' in text:
        text = text.rsplit('###Response', 1)[1]
    boxed = list(BOX.finditer(text))
    # DeepScaleR-style extraction prioritizes the final boxed answer. Never
    # reward an earlier valid box if the final one is incomplete.
    if boxed:
        match = boxed[-1]
        depth = 1
        for i in range(match.end(), len(text)):
            depth += (text[i] == '{') - (text[i] == '}')
            if depth == 0:
                return text[match.end():i].strip()
        return None
    # The original DAPO prompt also explicitly requests an Answer: line.
    matches = [(m.start(), m.group(1).strip()) for m in ANSWER_LINE.finditer(text)]
    return max(matches, default=(0, None))[1]


def normalized_answer(answer):
    if not answer or len(answer) > 512:
        return None
    answer = unicodedata.normalize("NFKC", answer).strip()
    if BOX.search(answer):
        answer = extract_answer(answer)
        if answer is None:
            return None
    answer = answer.replace("−", "-").replace(r"\left", "").replace(r"\right", "")
    answer = answer.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    answer = re.sub(r"\s+|\\[,!;]", "", answer).rstrip(".").strip("$")
    answer = answer.removeprefix(r"\(").removesuffix(r"\)")
    answer = answer.removeprefix(r"\[").removesuffix(r"\]").rstrip(".")
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", answer):
        answer = answer.replace(",", "")
    if not answer:
        return None
    if re.fullmatch(NUMBER, answer):
        return Fraction(answer)
    fraction = re.fullmatch(rf"({NUMBER})/({NUMBER})", answer)
    if fraction is None:
        fraction = re.fullmatch(rf"\\frac\{{({NUMBER})\}}\{{({NUMBER})\}}", answer)
    if fraction:
        numerator, denominator = map(Fraction, fraction.groups())
        return numerator / denominator if denominator else None
    return answer


def reward(text, answer, finish_reason):
    if finish_reason != "eos":
        return 0
    predicted = normalized_answer(extract_answer(text))
    return int(predicted is not None and predicted == normalized_answer(answer))


def score_completion(tokenizer, result, answer):
    ids = result.token_ids[:-1] if result.finish_reason == "eos" else result.token_ids
    return reward(tokenizer.decode(ids, skip_special_tokens=False), answer, result.finish_reason)
