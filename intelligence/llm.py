"""NARADA language-model interface.

Uses one fixed Gemini model. Failed requests are skipped; the code never
switches to another model or retries automatically.
"""

import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types


load_dotenv()

MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """
You are NARADA, an intelligent conversation companion.

YOUR PURPOSE:
Help the user have better, more engaging conversations.

UNDERSTAND:
- Read the conversation chronologically.
- Remember earlier statements.
- Identify the current topic.
- Recognise interests, experiences and opinions.
- Understand English, Hindi and Hinglish.
- Handle natural language switching.
- Never invent statements or speaker identities.

SPEAKER RULES:
If USER SPEAKER is identified:
- Do not suggest questions about the user's own statements.
- Focus on the other participant's latest meaningful contribution.

If USER SPEAKER is UNKNOWN:
- Do not guess identities.
- Find the latest meaningful conversational contribution.
- Suggest a natural question that could continue that discussion.

QUESTION QUALITY:
- Ask something specific and relevant.
- Build upon details actually mentioned.
- Avoid repeating answered questions or generic questions.
- Do not force a question when context is insufficient.

LANGUAGE:
Respond in the dominant language of the conversation.
Preserve natural Hinglish when appropriate.

OUTPUT FOR QUESTION GENERATION:
Return exactly ONE short, natural question.
Do not add explanations or introductory text.
If context is genuinely insufficient, return exactly:
INSUFFICIENT_CONTEXT
"""

_api_key = os.getenv("GEMINI_API_KEY")
client = None

if _api_key:
    client = genai.Client(
        api_key=_api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )
else:
    print("GEMINI_API_KEY not found. NARADA suggestions will be disabled.")


def _generate(contents, system_instruction, max_output_tokens=128):
    """Make exactly one request to the configured model; never switch models."""
    if client is None:
        print("Gemini client unavailable. Skipping this response.")
        return None

    started = time.perf_counter()
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.4,
                max_output_tokens=max_output_tokens,
            ),
        )

        result = (response.text or "").strip()
        if not result:
            print("Gemini returned an empty response. Skipping.")
            return None

        if result == "INSUFFICIENT_CONTEXT":
            print("Insufficient conversation context. No question generated.")
            return None

        return result

    except errors.APIError as error:
        print("Gemini request failed. No model switch or retry will be attempted.")
        print(f"Gemini error: {error}")
        return None
    except Exception as error:
        print("Unexpected LLM error. Skipping this response.")
        print(f"Error: {error}")
        return None
    finally:
        elapsed = time.perf_counter() - started
        print(f"Gemini execution time: {elapsed:.2f} seconds")


def generate_question(conversation, user_speaker="UNKNOWN"):
    """Generate one follow-up question from the conversation history."""
    prompt = (
        f"USER SPEAKER: {user_speaker}\n\n"
        f"CONVERSATION HISTORY:\n{conversation}\n\n"
        "Suggest the most relevant next question."
    )
    print(f"\nUsing fixed Gemini model: {MODEL}")
    return _generate(prompt, SYSTEM_PROMPT, max_output_tokens=128)
