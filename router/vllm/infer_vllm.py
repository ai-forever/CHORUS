"""Send the checkpoint's routing question to vLLM and apply CHORUS's threshold."""

import argparse
import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

from ..route import Router, checkpoint_dir, task_text


def systemone_body(model: str, state: str, schema: dict) -> dict:
    return {"model": model, "state": state, "questions": schema}


def post_json(url: str, body: dict, api_key: str | None = None) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def route_from_systemone(response: dict, router: Router) -> dict:
    usage = response.get("usage") or {}
    if usage.get("output_tokens") != 0:
        raise ValueError("Expected zero output tokens from the Clef-Flash joint head")
    answer = (response.get("answers") or {}).get("0") or {}
    probabilities = answer.get("probabilities") or {}
    raw = probabilities.get("true")
    if raw is None and answer.get("type") == "noul":
        raw = answer.get("noul")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or not 0 <= raw <= 1:
        raise ValueError("Expected a valid P(true) in SystemOne answer 0")
    probability = float(raw)
    return {
        "p_small_solves": probability,
        **router.decide(probability),
        "choice": answer.get("choice"),
        "confidence": answer.get("confidence"),
        "probabilities": probabilities,
        "usage": usage,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME", "chorus-router"))
    parser.add_argument("--checkpoint", type=Path, default=os.environ.get("MODEL") or checkpoint_dir())
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--messages-json")
    args = parser.parse_args()
    try:
        if args.messages_json is not None:
            messages = json.loads(args.messages_json)
            if not isinstance(messages, list) or not all(isinstance(item, dict) for item in messages):
                parser.error("--messages-json must be a JSON array of message objects")
            state = task_text(messages)
        else:
            state = args.text
        if not state.strip():
            parser.error("the task text is empty")
        metadata = json.loads((args.checkpoint / "decision_model.json").read_text(encoding="utf-8"))
        router = Router(metadata["threshold"])
        url = args.base_url.rstrip("/") + "/v1/systemone"
        body = systemone_body(args.model, state, metadata["schema"])
        response = post_json(url, body, os.environ.get("VLLM_API_KEY"))
        result = route_from_systemone(response, router)
    except urllib.error.HTTPError as error:
        parser.exit(1, f"HTTP {error.code} from {url}: {error.read().decode(errors='replace')[:500]}\n")
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
