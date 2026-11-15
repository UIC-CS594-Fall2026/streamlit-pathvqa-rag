import re


def extract_image_search_query(query_text):
    text = re.sub(r'\s+', ' ', str(query_text)).strip()
    patterns = [
        r"^(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?(?:show|display|find|retrieve|search\s+for)\s+(?:me\s+)?(?:(?:some|a|an|the)\s+)?(?:(?:pathology|histology|microscopic)\s+)?(?:images?|pictures?|slides?|micrographs?|examples?)\s+(?:of|for|showing|related\s+to)\s+(.+)$",
        r"^(?:please\s+)?(?:(?:can|could)\s+you\s+)?(?:show|display)\s+me\s+(.+)$",
        r"^(?:i\s+want\s+to\s+see|let\s+me\s+see|can\s+i\s+see)\s+(?:(?:some|a|an|the)\s+)?(?:(?:pathology|histology|microscopic)\s+)?(?:images?|pictures?|slides?|micrographs?|examples?)\s+(?:of|for|showing|related\s+to)\s+(.+)$",
        r"^(?:i\s+want\s+to\s+see|let\s+me\s+see|can\s+i\s+see)\s+(.+)$",
    ]
    excluded_starts = (
        'what ', 'why ', 'how ', 'whether ', 'if ', 'the difference ',
        'a comparison ', 'how to ', 'what happens ', 'what is ',
    )

    for pattern in patterns:
        match = re.match(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        search_text = match.group(1).strip()
        if search_text.lower().startswith(excluded_starts):
            return None
        search_text = re.sub(r'[\s?.!]+$', '', search_text).strip()
        search_text = search_text.strip('"\'“”‘’`')
        if search_text:
            return search_text
    return None
