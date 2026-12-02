"""OPTIONAL generation with any OpenAI-compatible chat API (Groq, Gemini's OpenAI endpoint, OpenAI, a local server...).
Set LLM_API_KEY, LLM_BASE_URL (e.g. https://api.groq.com/openai/v1) and LLM_MODEL. Without them the system answers extractively.
NOTE: written to the public API format; not exercised in the offline build environment, so test it with your own key."""
import json, os, urllib.request


def enabled():
    return bool(os.environ.get("LLM_API_KEY") and os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_MODEL"))


def generate(question, chunks):
    ctx = "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(chunks))
    prompt = ("Answer the question using ONLY the numbered context. Cite every claim like [1]. "
              "If the context does not contain the answer, reply exactly: NOT_ENOUGH_EVIDENCE. Do not give personal financial or legal advice.\n\n"
              f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:")
    body = json.dumps({"model": os.environ["LLM_MODEL"], "temperature": 0, "max_tokens": 300,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions", body,
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["LLM_API_KEY"]})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()
