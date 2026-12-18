"""Strict single-candidate protocol for C04 only, with deterministic local repair."""

import json
import time
from initskill.methods.report07_complete_v1.common import digest, dump, read, MODEL
from provider import Ark

ALIASES = {"reinforce": "structure", "structure_reinforcement": "structure"}


def instructions(label, inputs):
    common = '\nReturn exactly ONE JSON object with the sole key "candidates", an array with exactly one object. No markdown, comments, additional candidates or alternative field names.'
    if label.endswith("_skill"):
        return (
            common
            + """
Examples only. Use conditions from the actual evidence.
{"candidates":[{"rules":[
{"mode":"allow","action":"global","source":null,"target":null,"conditions":[["spread",">",0.25],["gray",">",0.4]],"cap":0.02,"advice":"Lower contrast slightly only if uncertainty is widespread."},
{"mode":"allow","action":"structure","source":null,"target":"gap","conditions":[["gap_count",">=",1],["target_solid_votes",">=",2]],"cap":0.03,"advice":"Only repair strongly supported gaps."},
{"mode":"allow","action":"transfer","source":"fringe","target":"thin","conditions":[["spread","<",0.35],["source_density","<",0.3],["target_density","<",0.5]],"cap":0.03,"advice":"Prefer supported, underfilled thin regions."},
{"mode":"veto","action":"transfer","source":"fringe","target":"thin","conditions":[["target_enhanced_share",">",0.6]],"cap":0,"advice":"Avoid duplicate reinforcement."},
{"mode":"limit","action":"transfer","source":"fringe","target":"thin","conditions":[["target_solid_votes","<",2]],"cap":0.01,"advice":"Limit uncertain transfers."}]}]}"""
        )
    if label != "action":
        return common
    rule = ',"rule_id":"S1"' if "rules" in inputs else ""
    return (
        common
        + """
The only accepted action values are keep, global, structure, transfer. No synonyms. Output one of these shapes, replacing example values with valid IDs, permitted actions and limits from THIS input. If unsure, choose keep. Do not return a bare action.
{"candidates":[{"action":"keep"}]}
{"candidates":[{"action":"global","shift":-0.02,"target":null,"moves":[]RULE}]}
{"candidates":[{"action":"structure","shift":0,"target":"R6","moves":[]RULE}]}
{"candidates":[{"action":"transfer","shift":0,"target":null,"moves":[{"source":"R2","target":"R5","fraction":0.04}]RULE}]}""".replace(
            "RULE", rule
        )
    )


def unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("Duplicate JSON field")
        out[k] = v
    return out


def decode(content, validate):
    obj = json.loads(content, object_pairs_hook=unique)
    changes = []
    if isinstance(obj, dict) and "candidates" in obj:
        if (
            set(obj) != {"candidates"}
            or not isinstance(obj["candidates"], list)
            or len(obj["candidates"]) != 1
        ):
            raise ValueError("Expected exactly one candidate and no extra fields")
        obj = obj["candidates"][0]
    else:
        changes.append("wrapped_single_object")
    if not isinstance(obj, dict):
        raise ValueError("Expected candidate object")
    for q in [obj] + (obj.get("rules") if isinstance(obj.get("rules"), list) else []):
        if (
            isinstance(q, dict)
            and isinstance(q.get("action"), str)
            and q["action"] in ALIASES
        ):
            changes.append(q["action"] + " -> structure")
            q["action"] = "structure"
    return validate(obj), changes


class JointArk(Ark):
    """Replay existing valid answers. At most two schema corrections, four total attempts."""

    def request_candidates(
        self,
        case,
        label,
        inputs,
        count,
        guidance,
        validate_item,
        *,
        budget,
        retry_budget=16000,
    ):
        if count != 1:
            raise ValueError("Joint requests require one candidate")
        folder = case / "requests" / label
        cache = folder / "decision.json"
        first = folder / "request.json"
        text = json.dumps(inputs, ensure_ascii=False, allow_nan=False)

        def build(prompt):
            return dict(
                model=MODEL,
                thinking={"type": "enabled"},
                reasoning_effort="low",
                temperature=0.2,
                response_format={"type": "json_object"},
                messages=[
                    dict(role="system", content=prompt),
                    dict(role="user", content=text),
                ],
            )

        current = build(guidance + instructions(label, inputs))
        original = read(first) if first.exists() else current
        if original != current and original != build(guidance):
            raise ValueError("Changed payload or protocol: " + label)
        identity = digest(original)
        if cache.exists():
            saved = read(cache)
            if saved["identity"] != identity:
                raise ValueError("Cached input mismatch")
            if saved.get("contract") == 2 or saved["status"] not in (
                "invalid_envelope",
                "invalid_candidate",
                "truncated",
            ):
                return saved
        else:
            dump(first, original)
        receipts = []
        errors = []
        fixes = []
        corrections = 0
        recipe = None
        messages = current["messages"].copy()
        reason = "api_failed"
        for index in range(1, 5):
            path = folder / f"attempt_{index}"
            receipt = path / "receipt.json"
            started = path / "started.json"
            response = path / "response.json"
            raw = None
            if receipt.exists() or started.exists():
                if response.exists():
                    raw = read(response)
                if receipt.exists():
                    entry = read(receipt)
                else:
                    entry = dict(
                        status="uncertain_after_interrupt",
                        usage=(raw or {}).get("usage"),
                        max_tokens=read(started)["max_tokens"],
                    )
                    dump(receipt, entry)
            else:
                request = dict(current, messages=messages, max_tokens=budget)
                dump(path / "request.json", request)
                self.pacer.wait()
                dump(started, dict(max_tokens=budget))
                start = time.monotonic()
                try:
                    raw = self.client.chat.completions.create(
                        **{k: v for k, v in request.items() if k != "thinking"},
                        extra_body={"thinking": request["thinking"]},
                    ).model_dump(mode="json")
                    dump(response, raw)
                    entry = dict(
                        status="received",
                        model=raw.get("model"),
                        usage=raw.get("usage"),
                        finish_reason=raw["choices"][0]["finish_reason"],
                    )
                except Exception as exc:
                    entry = dict(
                        status="request_failed",
                        error_type=type(exc).__name__,
                        http_status=getattr(exc, "status_code", None),
                    )
                entry.update(seconds=time.monotonic() - start, max_tokens=budget)
                dump(receipt, entry)
            receipts.append(entry)
            if raw is None:
                reason = "api_failed"
                status = entry.get("http_status")
                if status == 429:
                    self.pacer.backoff(30 * index)
                elif status in (500, 502, 503, 504) or entry.get("error_type") in (
                    "APITimeoutError",
                    "APIConnectionError",
                ):
                    self.pacer.backoff(5 * index)
                elif entry["status"] != "uncertain_after_interrupt":
                    break
                continue
            if raw.get("model") != MODEL:
                reason = "model_mismatch"
                break
            choice = raw["choices"][0]
            if choice["finish_reason"] == "length":
                budget = retry_budget
                reason = "truncated"
                continue
            if choice["finish_reason"] != "stop":
                reason = "invalid_reply"
                break
            content = choice["message"]["content"]
            try:
                recipe, fixes = decode(content, validate_item)
                reason = "ok"
                break
            except (TypeError, ValueError) as exc:
                reason = "invalid_candidate"
                error = str(exc)[:240]
                errors.append(error)
                if corrections >= 2 or index == 4:
                    break
                corrections += 1
                messages = current["messages"] + [
                    dict(role="assistant", content=content or "{}"),
                    dict(
                        role="user",
                        content="Validation error: "
                        + error
                        + ". Repair only the JSON schema or invalid fields. Keep the same algorithm, valid parameters and intended action. Do not generate a different proposal. If an online edit is impossible, choose keep. Return exactly one candidates array with one object.",
                    ),
                ]
        # Revalidation can accept an earlier raw answer. Keep accounting for all old calls.
        used_attempt = len(receipts)
        for later in range(used_attempt + 1, 5):
            previous = folder / f"attempt_{later}" / "receipt.json"
            if previous.exists():
                receipts.append(read(previous))
        result = dict(
            accepted_attempt=used_attempt if reason == "ok" else None,
            contract=2,
            identity=identity,
            status=reason,
            recipes=[recipe],
            errors=errors,
            normalizations=fixes,
            attempts=len(receipts),
            seconds=sum(e.get("seconds", 0.0) for e in receipts),
            billed_attempts=sum(bool(e.get("usage")) for e in receipts),
            input_tokens=sum(
                (e.get("usage") or {}).get("prompt_tokens", 0) for e in receipts
            ),
            output_tokens=sum(
                (e.get("usage") or {}).get("completion_tokens", 0) for e in receipts
            ),
        )
        dump(cache, result)
        return result
