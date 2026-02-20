use std::sync::LazyLock;

use regex::Regex;

static HALLUCINATION_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        // Only punctuation/whitespace
        Regex::new(r"^[\s.!?,;:…]*$").unwrap(),
        // Bracketed annotations like [Music]
        Regex::new(r"^\[.*\]$").unwrap(),
        // Music
        Regex::new(r"^[\s]*(music|Music|MUSIC)[\s]*$").unwrap(),
        // Parenthetical annotations
        Regex::new(r"^[\s]*\(.*\)[\s]*$").unwrap(),
    ]
});

/// Check for repeated phrases (backreferences not supported in regex crate).
fn has_repeated_phrase(text: &str) -> bool {
    let len = text.len();
    // Check for any substring of length 5+ repeated 3+ consecutive times
    for phrase_len in 5..=len / 3 {
        let phrase = &text[..phrase_len];
        let mut count = 0;
        let mut pos = 0;
        while pos + phrase_len <= len && &text[pos..pos + phrase_len] == phrase {
            count += 1;
            pos += phrase_len;
        }
        if count >= 3 {
            return true;
        }
    }
    false
}

/// Returns true if the text looks like a hallucination.
pub fn is_hallucination(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    if HALLUCINATION_PATTERNS.iter().any(|p| p.is_match(trimmed)) {
        return true;
    }
    has_repeated_phrase(trimmed)
}
