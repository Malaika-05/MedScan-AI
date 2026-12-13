import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()  # works locally

# On HuggingFace, key comes from Space Secrets
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not set. Add it in Space Settings → Variables and Secrets")

client = Groq(api_key=api_key)
# Override in Space Variables (e.g. GROQ_MODEL=qwen/qwen3.6-27b) without touching code
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

SYSTEM_PROMPT = """...keep your existing system prompt unchanged..."""


def _chat(prompt: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.5,
        max_completion_tokens=1024,   # headroom for reasoning + ~280-word answer
        reasoning_effort="low",       # gpt-oss only; remove if you switch to a non-reasoning model
    )
    return (response.choices[0].message.content or "").strip()


def explain_symptoms(
    symptom_text: str,
    bert_prediction: dict,
    rag_context: str = "",
    patient_language: str = "english",
) -> str:

    lang_note = (
        "Reply in simple Urdu mixed with English medical terms only."
        if patient_language == "urdu"
        else "Reply in simple conversational English."
    )

    context_section = (
        f"\nRelevant medical facts:\n{rag_context}\n" if rag_context else ""
    )

    top3_text = ", ".join(
        f"{x['label']} ({x['score']*100:.0f}%)" for x in bert_prediction["top_3"]
    )

    prompt = f"""{lang_note}

Patient says: "{symptom_text}"

AI detected: {bert_prediction['category']} ({bert_prediction['confidence']*100:.1f}% confidence)
Other possibilities: {top3_text}
{context_section}

Now respond as their friendly doctor friend using the exact structure from your instructions.
Do not add extra sections. Do not repeat the symptoms back. Get straight to the point warmly."""

    return _chat(prompt)


def explain_report(
    extracted_text: str,
    detected_regions: list,
    patient_language: str = "english",
    rag_context: str = "",
) -> str:

    region_summary = (
        ", ".join(r["class"] for r in detected_regions)
        if detected_regions else "full report"
    )

    lang_note = (
        "Reply in simple Urdu mixed with English medical terms only."
        if patient_language == "urdu"
        else "Reply in simple conversational English."
    )

    context_section = (
        f"\nRelevant medical facts:\n{rag_context}\n" if rag_context else ""
    )

    prompt = f"""{lang_note}

Patient uploaded a medical report. Detected sections: {region_summary}

Report content:
{extracted_text}
{context_section}
Analyze this report as their friendly doctor friend using this structure:

🔍 What this report shows: 2 sentences — what the key findings mean in plain words.

📊 Values to note: highlight any abnormal values in 1 line each — say if HIGH or LOW and what it means.

💊 What to do now: 2-3 practical steps including one home remedy if relevant.

⚠️ If ignored: 2 sentences on consequences of leaving abnormal values unaddressed.

🚨 See a doctor urgently if: 2-3 specific red flags from this report.

Keep under 280 words. Be warm and clear."""

    return _chat(prompt)


def test_groq_connection():
    try:
        r = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Say: MedScan AI ready"}],
            max_completion_tokens=200,
            reasoning_effort="low",
        )
        print("Groq connected:", r.choices[0].message.content)
        return True
    except Exception as e:
        print(f"Groq connection failed: {e}")
        return False