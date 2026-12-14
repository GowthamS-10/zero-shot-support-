"""Compare three system prompts on 10 zero-shot support tickets."""

import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
VERSIONS = {"v1": "full prompt", "v2": "no output format", "v3": "no constraints"}
CATEGORIES = ("Billing", "Account", "Technical", "Shipping", "Feedback")
PRIORITIES = ("High", "Normal", "Low")
TICKETS = (
    ("I was billed twice for my subscription yesterday.", "Billing", "Normal"),
    ("Please send me last month's invoice for my records.", "Billing", "Low"),
    ("I forgot my password and the reset email has not arrived.", "Account", "Normal"),
    ("My account email changed and I did not authorize it.", "Account", "High"),
    ("The dashboard is down for everyone in our office.", "Technical", "High"),
    ("Export fails in Firefox, but it works in Chrome.", "Technical", "Normal"),
    ("Tracking says delivered, but my package never arrived.", "Shipping", "Normal"),
    ("Can I get an estimated arrival date? The parcel is on schedule.", "Shipping", "Low"),
    ("I would love to see dark mode in the mobile app.", "Feedback", "Low"),
    ("Checkout crashes and my shop has no other way to accept orders.", "Technical", "High"),
)


def extract_labels(reply):
    """Apply the same JSON and plain-text scoring rules to every version."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        data = None

    fields = (("category", CATEGORIES), ("priority", PRIORITIES))
    exact_json = (
        isinstance(data, dict)
        and set(data) == {"category", "priority"}
        and all(isinstance(value, str) for value in data.values())
    )
    labels = []
    for field, allowed in fields:
        if isinstance(data, dict):
            value = data.get(field)
            match = (
                [label for label in allowed if label.casefold() == value.strip().casefold()]
                if isinstance(value, str) else []
            )
        else:
            # Prefer a labeled field in a prose or Markdown reply.
            explicit = re.search(
                rf"\b{field}\b[\s*\"']*[:=][\s*\"']*({'|'.join(allowed)})\b",
                reply, re.IGNORECASE,
            )
            text = explicit[1] if explicit else reply
            match = [label for label in allowed if re.search(rf"\b{label}\b", text, re.I)]
        labels.append(match[0] if len(match) == 1 else "")
    return labels[0], labels[1], exact_json


def main():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = {
        version: (ROOT / "prompts" / f"{version}.txt").read_text(encoding="utf-8")
        for version in VERSIONS
    }
    torch.set_num_threads(4)
    path = snapshot_download(
        MODEL, revision=REVISION,
        allow_patterns=["*.json", "merges.txt", "model.safetensors"],
    )
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path)
    model.eval()

    lines = [
        f"Model: {MODEL} ({REVISION})",
        "A ticket is correct when both labels match. Incomplete pairs count as incorrect.",
    ]
    rows = []
    previous = None
    for version, description in VERSIONS.items():
        conversations = [
            [
                {"role": "system", "content": prompts[version]},
                {"role": "user", "content": f"Classify this support ticket: {ticket}"},
            ]
            for ticket, _, _ in TICKETS
        ]
        inputs = tokenizer.apply_chat_template(
            conversations, tokenize=True, padding=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=64, do_sample=False,
                temperature=1.0, top_p=1.0, top_k=50,
                pad_token_id=tokenizer.eos_token_id,
            )
        replies = tokenizer.batch_decode(
            generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
        )

        predictions = []
        correct = json_count = incomplete = 0
        for ticket_id, ((ticket, gold_category, gold_priority), reply) in enumerate(
            zip(TICKETS, replies, strict=True), start=1
        ):
            category, priority, exact_json = extract_labels(reply)
            pair = (category, priority)
            match = pair == (gold_category, gold_priority)
            predictions.append(pair)
            correct += match
            json_count += exact_json
            incomplete += not (category and priority)
            rows.append({
                "version": version,
                "ticket_id": ticket_id,
                "ticket": ticket,
                "reference_category": gold_category,
                "reference_priority": gold_priority,
                "predicted_category": category,
                "predicted_priority": priority,
                "correct": match,
                "exact_json": exact_json,
                "raw_reply": reply,
            })
        total = len(TICKETS)
        summary = f"{version} ({description}): {correct}/{total} correct ({correct / total:.0%})"
        print(summary, flush=True)
        lines.extend([summary, f"  Exact JSON: {json_count}/{total}; incomplete pairs: {incomplete}/{total}"])
        if previous is not None:
            previous_version, previous_predictions = previous
            changed = [
                str(ticket_id)
                for ticket_id, (old, new) in enumerate(zip(previous_predictions, predictions), start=1)
                if old != new
            ]
            lines.append(f"  {previous_version} to {version} changed tickets: {', '.join(changed) or 'none'}")
        previous = (version, predictions)

    with (ROOT / "task9-results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "task9-summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved task9-results.csv and task9-summary.txt.", flush=True)


if __name__ == "__main__":
    main()
