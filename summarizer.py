import json
import os
import anthropic

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

SUMMARY_FIELDS = [
    "professional_experience",
    "education",
    "motivation",
    "reason_for_leaving",
    "notice_period",
    "salary_expectation",
    "key_strengths",
    "red_flags",
    "overall_impression",
]

_SYSTEM_PROMPT = """You are an expert HR assistant. Given an interview transcript, extract structured information about the candidate.
Return ONLY a valid JSON object with exactly these keys:
- professional_experience: string summarising roles, companies, years, key achievements
- education: string with degrees, institutions, graduation years
- motivation: string explaining why candidate is interested in this role
- reason_for_leaving: string with reason for leaving current/last job
- notice_period: string indicating when candidate can start
- salary_expectation: string with stated salary range or figure
- key_strengths: string listing top 3-5 strengths observed
- red_flags: string listing any concerns, gaps, or inconsistencies (or "None noted")
- overall_impression: string with 2-3 sentence overall assessment

If a field was not discussed in the interview, write "Not discussed" for that field.
Return only the JSON object — no markdown, no explanation."""


def summarize(transcript: str) -> dict:
    """Send transcript to Claude and return structured summary dict."""
    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            system=_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Please summarize this interview transcript:\n\n{transcript}",
                }
            ],
        )
        raw = response.content[0].text.strip()
        # Strip markdown code fences if Claude wraps with them
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw)
    except Exception as e:
        return {"error": str(e), "raw_transcript": transcript}
