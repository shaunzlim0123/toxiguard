"""Unit tests for data preprocessing."""

import pytest

from src.data.preprocessor import TextCleaner


class TestTextCleaner:
    """Tests for TextCleaner class."""

    def test_clean_text_basic(self):
        """Test basic text cleaning."""
        text = "  Hello World!  "
        result = TextCleaner.clean_text(text)
        assert result == "hello world!"

    def test_clean_text_url_removal(self):
        """Test URL removal."""
        text = "Check out https://example.com for more info"
        result = TextCleaner.clean_text(text, remove_urls=True)
        assert "https://" not in result
        assert "example.com" not in result

    def test_clean_text_email_removal(self):
        """Test email removal."""
        text = "Contact me at test@example.com"
        result = TextCleaner.clean_text(text, remove_emails=True)
        assert "@" not in result

    def test_clean_text_html_removal(self):
        """Test HTML tag removal."""
        text = "<p>Hello <b>World</b></p>"
        result = TextCleaner.clean_text(text, remove_html=True)
        assert "<" not in result
        assert ">" not in result

    def test_clean_text_mention_removal(self):
        """Test mention removal."""
        text = "Hello @username how are you?"
        result = TextCleaner.clean_text(text, remove_mentions=True)
        assert "@username" not in result

    def test_clean_text_lowercase(self):
        """Test lowercase conversion."""
        text = "HELLO WORLD"
        result = TextCleaner.clean_text(text, lowercase=True)
        assert result == "hello world"

    def test_clean_text_no_lowercase(self):
        """Test preserving case."""
        text = "Hello World"
        result = TextCleaner.clean_text(text, lowercase=False)
        assert "Hello" in result
        assert "World" in result

    def test_clean_text_unicode_normalization(self):
        """Test unicode normalization."""
        text = "café résumé"
        result = TextCleaner.clean_text(text, normalize_unicode=True)
        assert result  # Just check it doesn't crash

    def test_clean_text_empty_input(self):
        """Test empty input handling."""
        result = TextCleaner.clean_text("")
        assert result == ""

    def test_clean_text_non_string_input(self):
        """Test non-string input handling."""
        result = TextCleaner.clean_text(None)
        assert result == ""

    def test_clean_text_whitespace_normalization(self):
        """Test whitespace normalization."""
        text = "Hello   \n\n  World"
        result = TextCleaner.clean_text(text)
        assert "  " not in result
        assert "\n" not in result

    def test_clean_text_complex(self):
        """Test complex text with multiple elements."""
        text = """
        Check @user's post at https://test.com!
        Contact: test@email.com
        <script>alert('xss')</script>
        """
        result = TextCleaner.clean_text(
            text,
            remove_urls=True,
            remove_emails=True,
            remove_html=True,
            remove_mentions=True,
        )
        assert "https://" not in result
        assert "@" not in result
        assert "<" not in result
