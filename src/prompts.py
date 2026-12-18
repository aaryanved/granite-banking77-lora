"""The two prompt formats used in this project. Written once, imported everywhere.

Baseline prompt (zero-shot and few-shot Granite):
    system: instruction + the full list of 77 labels (+ few-shot examples for few-shot)
    user:   "Query: <text>"
The system message is identical for every item, so its KV cache is computed once
and reused (prompt caching). The query comes last.

Fine-tuning prompt (LoRA training and LoRA evaluation):
    system: short instruction, no label list
    user:   "Query: <text>"
    assistant: "<label>"
The label list is left out on purpose: with 77 labels each training example would be
about 15 times longer. The adapter has to learn the label set from the training data.
"""

BASELINE_INSTRUCTION = (
    "You are an intent classifier for an online banking app. "
    "Classify the customer query into exactly one of the intent labels listed below. "
    "Reply with the label only, written exactly as it appears in the list, and nothing else."
)

FINETUNE_INSTRUCTION = (
    "Classify the online banking customer query into its intent label. "
    "Reply with the label only."
)


def baseline_system(labels, examples=None):
    """System message for zero-shot (examples=None) or few-shot prompts.

    examples: list of (text, label) pairs shown before the query.
    """
    parts = [BASELINE_INSTRUCTION, "", "Labels:"]
    parts += labels
    if examples:
        parts += ["", "Examples:"]
        for text, label in examples:
            parts += [f"Query: {text}", f"Label: {label}", ""]
        parts = parts[:-1]
    return "\n".join(parts)


def user_message(text):
    return f"Query: {text}"


def baseline_messages(text, labels, examples=None):
    return [
        {"role": "system", "content": baseline_system(labels, examples)},
        {"role": "user", "content": user_message(text)},
    ]


def finetune_messages(text, label=None):
    msgs = [
        {"role": "system", "content": FINETUNE_INSTRUCTION},
        {"role": "user", "content": user_message(text)},
    ]
    if label is not None:
        msgs.append({"role": "assistant", "content": label})
    return msgs
