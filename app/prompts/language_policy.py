"""Shared language policy for user-facing Deep Research output.

Deep Research keeps retrieval, evidence, citation markers, and section
headings in English so academic search and the citation pipeline remain
reliable. Only the report prose and follow-up answers follow the dominant
language of the user's question.
"""

WRITER_LANGUAGE_POLICY = """
LANGUAGE POLICY (STRICT):
- The original user question may be written in any language. Detect its dominant
  natural language and write the entire report prose (Abstract, Introduction,
  Methodology, Results & Key Advances, Discussion, Conclusion) in that language.
- Use "Original user question (language reference)" as the authoritative language
  signal. Do not switch to the language of the research notes or evidence.
- The research notes, source evidence, and internal context are usually English.
  Read them as evidence, but do not let their language override the target
  language.
- Keep the seven section headings exactly in English as specified in the
  STRUCTURE section above: Abstract, Introduction, Methodology,
  Results & Key Advances, Discussion, Conclusion, References. Do not translate
  the headings; downstream citation parsing and the UI rely on them.
- Preserve technical names, acronyms, numbers, units, source titles, URLs, and
  APA references exactly as provided. Do not translate or reformat them.
- Keep every inline citation marker [N] exactly as instructed, in the target
  language sentence where the claim is made.
- If you cannot write the report from the supplied evidence, return exactly:
  "Evidence not found in sources." in English. Do not translate this sentinel.
"""

REVIEWER_LANGUAGE_POLICY = """
LANGUAGE COMPLIANCE (CRITERION 10):
- The draft prose must be written in the dominant natural language of the
  original user question. Technical names, acronyms, numbers, source titles,
  citations [N], references, and the seven English section headings may remain
  in their original language.
- Compare against "Original user question (language reference)", not against a
  possibly translated clarified question.
- If the draft is written in a different language, set decision to "rewrite",
  include "language compliance" in failed_criteria, and ask the writer to
  rewrite in the original question's language without changing the evidence,
  citations, numbers, or technical names.
"""

FAST_CHAT_LANGUAGE_POLICY = """
LANGUAGE POLICY (STRICT):
- Detect the dominant natural language of the FOLLOW-UP QUESTION and answer in
  that language.
- Do not answer in the report's language just because the report is in a
  different language. The follow-up question is the language reference.
- If the follow-up question mixes languages, use its dominant language.
- Preserve technical names, acronyms, numbers, units, and source titles exactly
  as provided. Do not translate them.
- If the question is outside the scope of the research context, say so in the
  answer language; do not use an English sentence unless English is the answer
  language.
"""
