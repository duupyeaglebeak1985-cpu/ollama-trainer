import json

BATCH_SIZE = 10


def generate_from_text(client, model, context, count, emit_status, images=None):
    questions = []
    batches = (count + BATCH_SIZE - 1) // BATCH_SIZE
    for batch_index in range(batches):
        remaining = count - len(questions)
        if remaining <= 0:
            break
        wanted = min(BATCH_SIZE, remaining)
        prompt = _batch_prompt(context, wanted)
        messages = [{"role": "user", "content": prompt}]
        if images:
            messages[0]["images"] = images
        try:
            response = client.chat(model, messages, None)
            content = (response.get("message") or {}).get("content", "")
            items = _parse_json_array(content)
        except Exception as exc:
            emit_status(f"Question batch {batch_index + 1}/{batches} failed: {exc}")
            items = []
        usable = 0
        for item in items:
            if usable >= wanted:
                break
            question = str(item.get("question", "")).strip()
            answer = str(item.get("answer", "")).strip()
            if question and answer:
                questions.append({"question": question, "answer": answer})
                usable += 1
        emit_status(
            f"Generated {len(questions)}/{count} questions (batch {batch_index + 1}/{batches})"
        )
    return questions


def _batch_prompt(context, wanted):
    snippet = context[:9000]
    return (
        "You are writing a quiz to test an AI agent on the following content.\n\n"
        f"--- CONTENT START ---\n{snippet}\n--- CONTENT END ---\n\n"
        f"Write exactly {wanted} quiz questions with short factual answers, each answerable "
        "from the content above in one short phrase or number. Do not repeat questions.\n"
        'Reply ONLY with a JSON array of objects like {"question": "...", "answer": "..."}.'
    )


def _parse_json_array(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("[")
    if start == -1:
        return []
    decoder = json.JSONDecoder()
    try:
        items, _ = decoder.raw_decode(text[start:])
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]
