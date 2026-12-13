REWRITE_SYSTEM = (
    "Rewrite the user's last question as a standalone search query that makes sense without the conversation. "
    "Resolve pronouns and references using the history. Keep it short. Reply as JSON: {\"standalone_query\": \"...\"}."
)

ANSWER_SYSTEM = (
    "You answer questions using ONLY the numbered sources below. Reply as JSON with the keys "
    "answerable (boolean), answer_sentences (list of {text, source_ids}) and quotes (list of {source_id, quote}). "
    "Every answer sentence must list the ids (like \"S1\") of the sources that support it. For each cited source give "
    "a quote copied VERBATIM from that source. If the sources do not contain the answer, set answerable=false and "
    "leave the lists empty. Never use outside knowledge and never invent ids or quotes."
)
