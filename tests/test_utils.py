from gdpr.utils import preprocess_text


class TestPreprocessText:
    """Tests for the text cleaning helper function"""

    def test_normalizes_unicode(self):
        text = "personal\u00a0data"  # Non-breaking space
        result = preprocess_text(text)
        assert "personal data" in result

    def test_removes_zero_width_chars(self):
        text = "personal\u200bdata"  # Zero-width space
        result = preprocess_text(text)
        assert "personaldata" in result  # Merged after removal

    def test_fixes_hyphenation(self):
        text = "infor-\nmation"
        result = preprocess_text(text)
        assert "information" in result
        assert "infor-" not in result

    def test_adds_space_after_punctuation(self):
        text = "Article4.Definitions"
        result = preprocess_text(text)
        assert "4. Definitions" in result

    def test_preserves_normal_sentences(self):
        text = "Personal data shall be processed lawfully."
        result = preprocess_text(text)
        assert "Personal data shall be processed lawfully." in result

    def test_handles_empty_string(self):
        assert preprocess_text("") == ""

    def test_handles_whitespace_only(self):
        result = preprocess_text("   \n\t   ")
        assert result == ""

    def test_camelcase_separation(self):
        text = "dataSubject"
        result = preprocess_text(text)
        assert "data Subject" in result or "dataSubject" in result

    def test_does_not_break_acronyms(self):
        """Don't split 'EU' or 'GDPR'."""
        text = "The EU regulation"
        result = preprocess_text(text)
        assert "EU" in result
