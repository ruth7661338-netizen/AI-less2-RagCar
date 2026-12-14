from rag.answer import Answer, Citation, verify_citations
from rag.chunking import Chunk

chunks = [
    Chunk("doc#0", "doc", "כותרת\nצינור נוזל הקירור\nמחובר ברפיון.", {}),
    Chunk("doc#1", "doc", "משך הבדיקה: כ־45 דקות.", {}),
]

answer = Answer(
    answer="...",
    insufficient_context=False,
    citations=[
        Citation(chunk_id="doc#0", quote="צינור נוזל הקירור מחובר ברפיון"),  # good: newlines in the chunk
        Citation(chunk_id="doc#1", quote="משך הבדיקה:   כ־45 דקות."),       # good: extra spaces in the quote
        Citation(chunk_id="doc#0", quote="צינור הבלמים"),                    # bad: not in the chunk
        Citation(chunk_id="doc#9", quote="משך הבדיקה"),                      # bad: chunk was not sent
        Citation(chunk_id="doc#1", quote="   "),                             # bad: empty quote
    ],
)

bad = verify_citations(answer, chunks)
for c in bad:
    print("BAD:", c.chunk_id, repr(c.quote))

assert [c.chunk_id for c in bad] == ["doc#0", "doc#9", "doc#1"], "unexpected result"
print("All tests passed")