"""Rebuild LLMRouterBench router inputs and optionally check train/validation overlap."""
import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

from evaluate import HERE, read_records


WRAP_PREFIXES = [
    # LLMRouterBench gpqa («multiple choice») и mmlupro («<предмет> question»)
    r'answer the following [a-z ]*?question the last line of your response should be of the following format '
    r'answer letter without quotes where letter is one of [a-z]+(?: think step by step before answering)?',
    # LLMRouterBench aime (только в prompt) и swe-bench (в origin_query / prompt)
    r'solve the following math problem step by step the last line of your response should only contain your '
    r'final answer inside a boxed command',
    r'you will be provided with a partial code base and an issue statement explaining a problem to resolve issue',
    # роутер, OBM: GPQA-Diamond, MMLU-Pro EN, HumanEval+
    r'what is the correct answer to this question',
    r'the following are multiple choice questions with answers about [a-z ]*? think step by step and then output '
    r'the answer in the format of the answer is x at the end question',
    r'please continue to complete the function you are not allowed to modify the given code and do the completion '
    r'only please return all completed function in a codeblock here is the given code to do completion',
]
WRAP_SUFFIXES = [
    r'(?:answer )?let s think step by step',
    r'give step by step reasoning before you answer and when you re ready to answer please use the format '
    r'the correct answer is insert answer here',
]
_PRE = [re.compile(r'^(?:' + p + r')(?: |$)') for p in WRAP_PREFIXES]
_SUF = [re.compile(r'(?:^| )(?:' + p + r')$') for p in WRAP_SUFFIXES]
# маркер варианта ответа в начале строки: «A) », «(A) », «A. », «Options: A. », «Choices:\n(A) »
_OPT = re.compile(r'(?m)^[ \t]*(?:Answer Choices:\s*|Choices:\s*|Options:\s*)?\(?([A-J])[).][ \t]+')


def norm(s):
    s = unicodedata.normalize('NFKC', s).lower()
    s = re.sub(r'[\W_]+', ' ', s)
    return ' '.join(s.split())


def strip_wrap(s):
    """Срезает известное обрамление промпта с краёв нормализованной строки (повторно, пока срезается)."""
    prev = None
    while prev != s:
        prev = s
        for rx in _PRE:
            s = rx.sub('', s, count=1)
        for rx in _SUF:
            s = rx.sub('', s, count=1)
    return s.strip()


def split_options(raw):
    """(вопрос, [варианты]) по первой последовательности маркеров A, B, C, ...; без вариантов — (raw, [])."""
    ms = list(_OPT.finditer(raw))
    for i, m in enumerate(ms):
        if m.group(1) != 'A':
            continue
        run = [m]
        for m2 in ms[i + 1:]:
            if m2.group(1) == chr(ord(run[-1].group(1)) + 1):
                run.append(m2)
        if len(run) >= 2:
            opts = [raw[a.end():(run[k + 1].start() if k + 1 < len(run) else len(raw))] for k, a in enumerate(run)]
            return raw[:run[0].start()], opts
    return raw, []


def normalized_question(text):
    question, _ = split_options(text)
    return strip_wrap(norm(question))


def question(dataset, row):
    if dataset in {"mmlupro", "gpqa"}:
        return row["prompt"]
    if dataset == "swe-bench":
        return row["origin_query"].split("<issue>", 1)[1].split("</issue>", 1)[0].strip()
    return row["origin_query"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("--manifest", type=Path, default=HERE / "queries.csv")
    parser.add_argument("--training-files", nargs="+", type=Path, help="Local train and validation JSONL files")
    args = parser.parse_args()
    stems = set()
    for path in args.training_files or []:
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    stems.add(normalized_question(json.loads(line)["instruction"]))
    stems.discard("")
    mismatches = []
    previous = None
    with args.manifest.open() as stream:
        for query in csv.DictReader(stream):
            dataset, split, index = query["id"].split("/")
            if (dataset, split) != previous:
                records = read_records(args.bench, dataset, split, "gpt-5")
                previous = dataset, split
            record = records[index]
            prompt = question(dataset, record)
            if args.training_files:
                variants = [prompt, record.get("origin_query"), record.get("prompt")]
                match = any(normalized_question(text) in stems for text in variants if isinstance(text, str))
                if match != bool(query["overlap"]):
                    mismatches.append(query["id"])
            else:
                print(json.dumps({"id": query["id"], "text": prompt}, ensure_ascii=False))
    if args.training_files:
        if mismatches:
            sys.exit(f"Overlap differs on {len(mismatches)} queries: {mismatches}")
        print("All manifest overlap flags reproduced.")


if __name__ == "__main__":
    main()
