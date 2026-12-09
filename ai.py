"""
The AI layer: turns "Emeka has been quiet for 28 days" into a message
the owner can actually send.

How it works
  1. If an ANTHROPIC_API_KEY is set, we ask Claude to write the message.
  2. If there is no key, or the request fails for any reason, we fall back
     to a ready-made template. The app never breaks because the AI is down,
     and the owner always gets something usable.

Privacy (NDPR): only the customer's FIRST NAME, what they bought, and how
many days have passed are sent to the AI service. Phone numbers, emails and
notes never leave the app.
"""
import os

import risk

DEFAULT_MODEL = "claude-sonnet-5-5"

SYSTEM_PROMPT = (
    "You write short follow-up messages for small business owners in Nigeria "
    "who want to win back customers they have not spoken to in a while. "
    "Write one message the owner can send on WhatsApp or SMS. Rules: warm, "
    "respectful and natural, in clear everyday English; at most 60 words; "
    "mention the customer's first name and what they bought or asked about; "
    "never invent discounts, prices, deadlines or promises; ask one simple, "
    "friendly question; end with the placeholder [Your name]. "
    "Return only the message text, nothing else."
)


def first_name(full_name):
    parts = (full_name or "").split()
    return parts[0] if parts else "there"


def _lower_first(text):
    """'Wedding cake order' -> 'wedding cake order' (but leave 'iPhone' / 'POS' alone)."""
    if len(text) > 1 and text[0].isupper() and text[1].islower():
        return text[0].lower() + text[1:]
    return text


def template_message(name, request_text, days, level):
    """The no-AI fallback. Plain, polite, and always available."""
    who = first_name(name)
    about = f" about your {_lower_first(request_text)}" if request_text else ""
    if level == risk.HIGH:
        return (
            f"Hello {who}, it has been a while since we last spoke{about}. "
            "I hope you are doing well. Is there anything you need from us, "
            "or anything we can do better? We would love to serve you again. "
            "[Your name]"
        )
    return (
        f"Hello {who}, just checking in{about}. "
        "How has everything been going? Let me know if there is anything "
        "you need. [Your name]"
    )


def _ask_claude(name, request_text, days, level):
    import anthropic  # imported here so the app still runs if it is not installed

    client = anthropic.Anthropic(
        api_key=os.environ["ANTHROPIC_API_KEY"], timeout=20.0, max_retries=1
    )
    details = (
        f"Customer first name: {first_name(name)}\n"
        f"What they bought or asked for: {request_text or 'not recorded'}\n"
        f"Days since last contact: {days}\n"
        f"Urgency: {level}"
    )
    response = client.messages.create(
        model=os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL),
        max_tokens=300,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": details}],
    )
    text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
    return text.strip()


def generate_followup(name, request_text, days, level):
    """Return {"message": str, "source": "claude" | "template"}."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            text = _ask_claude(name, request_text, days, level)
            if text:
                return {"message": text, "source": "claude"}
        except Exception:
            pass  # fall through to the template
    return {
        "message": template_message(name, request_text, days, level),
        "source": "template",
    }
