"""Answers a question from the retrieved chunks, as a Pydantic object with citations."""
from pydantic import BaseModel, Field

from rag.chunking import Chunk
import truststore
truststore.inject_into_ssl()
from types import SimpleNamespace

MODEL = "gemini-3.5-flash"

SYSTEM = """אתה עונה על שאלות של לקוחות חברת הרכב "אופק רכב".
ענה רק על סמך הקטעים שבתוך <chunk>. אל תשתמש בידע כללי.
לכל טענה בתשובה, הוסף ציטוט: מזהה הקטע וציטוט מדויק מתוכו, מילה במילה.
אם הקטעים לא מספיקים כדי לענות, החזר insufficient_context=true, בלי ציטוטים.
ענה בעברית, במשפטים קצרים."""


class Citation(BaseModel):
    chunk_id: str = Field(description="The chunk id, exactly as it appears in <chunk id=...>")
    quote: str = Field(description="An exact quote from that chunk, word for word")


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_context: bool


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks)


def ask(question: str, chunks: list[Chunk], client=None) -> tuple[Answer, object]:
    """Returns the parsed Answer and the token usage. Needs GEMINI_API_KEY in the environment."""
    if client is None:
        from google import genai
        client = genai.Client()          # reads GEMINI_API_KEY
    response = client.models.generate_content(
        model=MODEL,
        contents=f"{build_context(chunks)}\n\nשאלה: {question}",
        config={
            "system_instruction": SYSTEM,
            "response_mime_type": "application/json",
            "response_schema": Answer,
        },
    )
    meta = response.usage_metadata
    usage = SimpleNamespace(input_tokens=meta.prompt_token_count,
                            output_tokens=meta.candidates_token_count)
    return response.parsed, usage

def _normalize(s: str) -> str:
    """Collapse any run of spaces, tabs and newlines into a single space."""
    return " ".join(s.split())


def verify_citations(answer: Answer, chunks: list[Chunk]) -> list[Citation]:
    """Return the citations that are NOT backed by the chunks.

    A citation is bad if its chunk_id is not one of the chunks we sent,
    or if its quote does not appear in that chunk's text.
    An empty list means every citation checks out.
    """
    texts = {c.id: _normalize(c.text) for c in chunks}
    bad = []
    for cit in answer.citations:
        text = texts.get(cit.chunk_id)      # None = a chunk we never sent
        quote = _normalize(cit.quote)
        if text is None or not quote or quote not in text:
            bad.append(cit)
    return bad




