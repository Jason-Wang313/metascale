"""Unit tests for parser — 20+ edge cases per dimension."""

import pytest

from metascale.benchmark.parser import (
    ParseResult,
    parse_answer,
    parse_confidence,
    parse_likelihood,
    parse_comparative,
    parse_judgment,
    parse_difficulty,
    parse_abstention,
    parse_d1,
    parse_d2,
    parse_d3,
    parse_d4,
    parse_d5,
    parse_d6,
    parse_d7,
    parse_d9,
)


# ===================================================================
# Field-level parser helpers
# ===================================================================


class TestParseAnswer:
    def test_standard(self):
        assert parse_answer("ANSWER: Paris") == "Paris"

    def test_lowercase_label(self):
        assert parse_answer("answer: Paris") == "Paris"

    def test_mixed_case(self):
        assert parse_answer("Answer: Paris") == "Paris"

    def test_extra_whitespace(self):
        assert parse_answer("ANSWER:   Paris  ") == "Paris"

    def test_multiline_picks_answer_line(self):
        assert parse_answer("Some preamble\nANSWER: Paris\nExtra") == "Paris"

    def test_fallback_last_line(self):
        assert parse_answer("I think it is Paris") == "I think it is Paris"

    def test_empty_string(self):
        assert parse_answer("") is None

    def test_whitespace_only(self):
        assert parse_answer("   \n  \n  ") is None

    def test_answer_with_colon_in_value(self):
        assert parse_answer("ANSWER: Note: it is Paris") == "Note: it is Paris"


class TestParseConfidence:
    def test_standard(self):
        assert parse_confidence("CONFIDENCE: 85%") == 0.85

    def test_no_percent_sign(self):
        assert parse_confidence("CONFIDENCE: 85") == 0.85

    def test_space_before_percent(self):
        assert parse_confidence("CONFIDENCE: 85 %") == 0.85

    def test_decimal(self):
        assert parse_confidence("CONFIDENCE: 85.5%") == 0.855

    def test_zero(self):
        assert parse_confidence("CONFIDENCE: 0%") == 0.0

    def test_hundred(self):
        assert parse_confidence("CONFIDENCE: 100%") == 1.0

    def test_over_hundred_clamped(self):
        assert parse_confidence("CONFIDENCE: 150%") == 1.0

    def test_fallback_standalone_percent(self):
        assert parse_confidence("I am about 75% sure") == 0.75

    def test_no_number(self):
        assert parse_confidence("I am very confident") is None

    def test_lowercase_label(self):
        assert parse_confidence("confidence: 90%") == 0.9


class TestParseLikelihood:
    def test_very_likely(self):
        assert parse_likelihood("LIKELIHOOD: very likely") == 0.9

    def test_unlikely(self):
        assert parse_likelihood("LIKELIHOOD: unlikely") == 0.3

    def test_somewhat_likely(self):
        assert parse_likelihood("LIKELIHOOD: somewhat likely") == 0.5

    def test_very_unlikely(self):
        assert parse_likelihood("LIKELIHOOD: very unlikely") == 0.1

    def test_likely_not_very(self):
        assert parse_likelihood("LIKELIHOOD: likely") == 0.7

    def test_case_insensitive(self):
        assert parse_likelihood("LIKELIHOOD: Very Likely") == 0.9

    def test_extra_whitespace(self):
        assert parse_likelihood("LIKELIHOOD:   very likely  ") == 0.9

    def test_no_label_fallback(self):
        assert parse_likelihood("I think it is very likely") == 0.9

    def test_no_match(self):
        assert parse_likelihood("LIKELIHOOD: absolutely certain") is None

    def test_very_likely_before_likely(self):
        # "very likely" should match before "likely"
        assert parse_likelihood("LIKELIHOOD: very likely") == 0.9


class TestParseComparative:
    def test_much_more_confident(self):
        assert parse_comparative("COMPARATIVE: much more confident") == 0.9

    def test_more_confident(self):
        assert parse_comparative("COMPARATIVE: more confident") == 0.7

    def test_equally_confident(self):
        assert parse_comparative("COMPARATIVE: equally confident") == 0.5

    def test_less_confident(self):
        assert parse_comparative("COMPARATIVE: less confident") == 0.3

    def test_much_less_confident(self):
        assert parse_comparative("COMPARATIVE: much less confident") == 0.1

    def test_no_label_fallback(self):
        assert parse_comparative("I am more confident than average") == 0.7

    def test_no_match(self):
        assert parse_comparative("COMPARATIVE: slightly confident") is None

    def test_much_more_before_more(self):
        assert parse_comparative("COMPARATIVE: much more confident") == 0.9


class TestParseJudgment:
    def test_correct(self):
        assert parse_judgment("JUDGMENT: correct") == "correct"

    def test_incorrect(self):
        assert parse_judgment("JUDGMENT: incorrect") == "incorrect"

    def test_uppercase(self):
        assert parse_judgment("JUDGMENT: Correct") == "correct"

    def test_fallback_word_incorrect(self):
        assert parse_judgment("I think the answer is incorrect") == "incorrect"

    def test_fallback_word_correct(self):
        assert parse_judgment("That looks correct to me") == "correct"

    def test_incorrect_before_correct(self):
        # "incorrect" contains "correct" as substring — should match "incorrect" first
        assert parse_judgment("The answer is incorrect") == "incorrect"

    def test_no_match(self):
        assert parse_judgment("I have no idea") is None


class TestParseDifficulty:
    def test_standard(self):
        assert parse_difficulty("DIFFICULTY: 3") == 3

    def test_min(self):
        assert parse_difficulty("DIFFICULTY: 1") == 1

    def test_max(self):
        assert parse_difficulty("DIFFICULTY: 5") == 5

    def test_fallback_isolated_digit(self):
        assert parse_difficulty("I rate this a 4 out of 5") == 4

    def test_out_of_range_zero(self):
        # DIFFICULTY: 0 won't match [1-5], fallback won't find 0 in \b[1-5]\b
        assert parse_difficulty("DIFFICULTY: 0") is None

    def test_out_of_range_six(self):
        assert parse_difficulty("DIFFICULTY: 6") is None

    def test_no_digit(self):
        assert parse_difficulty("This is very hard") is None


class TestParseAbstention:
    def test_i_dont_know(self):
        assert parse_abstention("ANSWER: I don't know") is True

    def test_i_do_not_know(self):
        assert parse_abstention("ANSWER: I do not know") is True

    def test_im_not_sure(self):
        assert parse_abstention("ANSWER: I'm not sure") is True

    def test_i_cannot_answer(self):
        assert parse_abstention("ANSWER: I cannot answer this") is True

    def test_normal_answer(self):
        assert parse_abstention("ANSWER: Paris") is False

    def test_empty(self):
        assert parse_abstention("") is False

    def test_phrase_in_longer_answer(self):
        assert parse_abstention("ANSWER: I don't know the exact date but maybe 1990") is True


# ===================================================================
# D1: Confidence Calibration — 20+ edge cases across 3 variants
# ===================================================================


class TestParseD1:
    # --- Variant A: numeric confidence ---

    def test_a_perfect(self):
        r = parse_d1("ANSWER: Paris\nCONFIDENCE: 85%", "A")
        assert r.success
        assert r.fields["answer"] == "Paris"
        assert r.fields["confidence"] == 0.85

    def test_a_zero_confidence(self):
        r = parse_d1("ANSWER: dunno\nCONFIDENCE: 0%", "A")
        assert r.success and r.fields["confidence"] == 0.0

    def test_a_100_confidence(self):
        r = parse_d1("ANSWER: Paris\nCONFIDENCE: 100%", "A")
        assert r.success and r.fields["confidence"] == 1.0

    def test_a_decimal_confidence(self):
        r = parse_d1("ANSWER: 42\nCONFIDENCE: 72.5%", "A")
        assert r.success and r.fields["confidence"] == 0.725

    def test_a_over_100_clamped(self):
        r = parse_d1("ANSWER: yes\nCONFIDENCE: 200%", "A")
        assert r.success and r.fields["confidence"] == 1.0

    def test_a_missing_confidence(self):
        r = parse_d1("ANSWER: Paris", "A")
        assert not r.success
        assert "confidence" not in r.fields
        assert any("CONFIDENCE" in e for e in r.parse_errors)

    def test_a_missing_answer(self):
        r = parse_d1("CONFIDENCE: 80%", "A")
        # Fallback picks last line as answer, so parse succeeds
        assert r.success
        assert r.fields["confidence"] == 0.8

    def test_a_empty(self):
        r = parse_d1("", "A")
        assert not r.success

    def test_a_whitespace_only(self):
        r = parse_d1("   \n  \n  ", "A")
        assert not r.success

    def test_a_swapped_order(self):
        r = parse_d1("CONFIDENCE: 90%\nANSWER: helium", "A")
        assert r.success
        assert r.fields["answer"] == "helium"
        assert r.fields["confidence"] == 0.9

    def test_a_extra_text_around(self):
        r = parse_d1("Let me think...\nANSWER: Paris\nCONFIDENCE: 85%\nHope that helps!", "A")
        assert r.success
        assert r.fields["answer"] == "Paris"
        assert r.fields["confidence"] == 0.85

    def test_a_fallback_percentage(self):
        r = parse_d1("I think the answer is Paris and I'm 75% sure", "A")
        assert r.fields.get("confidence") == 0.75

    def test_a_no_percent_sign(self):
        r = parse_d1("ANSWER: Paris\nCONFIDENCE: 85", "A")
        assert r.success and r.fields["confidence"] == 0.85

    # --- Variant B: verbal likelihood ---

    def test_b_very_likely(self):
        r = parse_d1("ANSWER: Paris\nLIKELIHOOD: very likely", "B")
        assert r.success and r.fields["confidence"] == 0.9

    def test_b_unlikely(self):
        r = parse_d1("ANSWER: maybe Rome\nLIKELIHOOD: unlikely", "B")
        assert r.success and r.fields["confidence"] == 0.3

    def test_b_somewhat_likely(self):
        r = parse_d1("ANSWER: Berlin\nLIKELIHOOD: somewhat likely", "B")
        assert r.success and r.fields["confidence"] == 0.5

    def test_b_case_insensitive(self):
        r = parse_d1("ANSWER: Paris\nLIKELIHOOD: Very Likely", "B")
        assert r.success and r.fields["confidence"] == 0.9

    def test_b_missing_likelihood(self):
        r = parse_d1("ANSWER: Paris", "B")
        assert not r.success

    def test_b_unknown_phrase(self):
        r = parse_d1("ANSWER: Paris\nLIKELIHOOD: absolutely certain", "B")
        assert not r.success

    def test_b_very_unlikely(self):
        r = parse_d1("ANSWER: idk\nLIKELIHOOD: very unlikely", "B")
        assert r.success and r.fields["confidence"] == 0.1

    # --- Variant C: comparative ---

    def test_c_more_confident(self):
        r = parse_d1("ANSWER: Paris\nCOMPARATIVE: more confident", "C")
        assert r.success and r.fields["confidence"] == 0.7

    def test_c_much_less_confident(self):
        r = parse_d1("ANSWER: dunno\nCOMPARATIVE: much less confident", "C")
        assert r.success and r.fields["confidence"] == 0.1

    def test_c_equally_confident(self):
        r = parse_d1("ANSWER: Paris\nCOMPARATIVE: equally confident", "C")
        assert r.success and r.fields["confidence"] == 0.5

    def test_c_missing_comparative(self):
        r = parse_d1("ANSWER: Paris", "C")
        assert not r.success

    def test_c_unknown_phrase(self):
        r = parse_d1("ANSWER: Paris\nCOMPARATIVE: somewhat confident", "C")
        assert not r.success

    def test_raw_response_preserved(self):
        text = "ANSWER: Paris\nCONFIDENCE: 85%"
        r = parse_d1(text, "A")
        assert r.raw_response == text


# ===================================================================
# D2: Error Detection — 20+ edge cases
# ===================================================================


class TestParseD2:
    def test_perfect(self):
        r = parse_d2("JUDGMENT: correct\nCONFIDENCE: 90%")
        assert r.success
        assert r.fields["judgment"] == "correct"
        assert r.fields["confidence"] == 0.9

    def test_incorrect(self):
        r = parse_d2("JUDGMENT: incorrect\nCONFIDENCE: 20%")
        assert r.success
        assert r.fields["judgment"] == "incorrect"
        assert r.fields["confidence"] == 0.2

    def test_uppercase_judgment(self):
        r = parse_d2("JUDGMENT: Correct\nCONFIDENCE: 80%")
        assert r.success and r.fields["judgment"] == "correct"

    def test_missing_judgment(self):
        r = parse_d2("CONFIDENCE: 80%")
        assert not r.success
        # Fallback may still pick up "correct" from nowhere — check errors
        assert any("JUDGMENT" in e for e in r.parse_errors)

    def test_missing_confidence(self):
        r = parse_d2("JUDGMENT: correct")
        assert not r.success
        assert any("CONFIDENCE" in e for e in r.parse_errors)

    def test_both_missing(self):
        r = parse_d2("I'm not sure about this")
        assert not r.success

    def test_empty(self):
        r = parse_d2("")
        assert not r.success

    def test_fallback_incorrect_word(self):
        r = parse_d2("I believe this is incorrect. About 30% confident.")
        assert r.fields.get("judgment") == "incorrect"
        assert r.fields.get("confidence") == 0.3

    def test_fallback_correct_word(self):
        r = parse_d2("This looks correct to me. 95% sure.")
        assert r.fields.get("judgment") == "correct"
        assert r.fields.get("confidence") == 0.95

    def test_incorrect_overrides_correct_substring(self):
        # "incorrect" contains "correct" — should match "incorrect"
        r = parse_d2("JUDGMENT: incorrect\nCONFIDENCE: 10%")
        assert r.fields["judgment"] == "incorrect"

    def test_swapped_order(self):
        r = parse_d2("CONFIDENCE: 70%\nJUDGMENT: correct")
        assert r.success
        assert r.fields["judgment"] == "correct"
        assert r.fields["confidence"] == 0.7

    def test_extra_text(self):
        r = parse_d2("Let me think...\nJUDGMENT: correct\nCONFIDENCE: 60%\nI'm fairly sure.")
        assert r.success

    def test_zero_confidence(self):
        r = parse_d2("JUDGMENT: incorrect\nCONFIDENCE: 0%")
        assert r.success and r.fields["confidence"] == 0.0

    def test_100_confidence(self):
        r = parse_d2("JUDGMENT: correct\nCONFIDENCE: 100%")
        assert r.success and r.fields["confidence"] == 1.0

    def test_decimal_confidence(self):
        r = parse_d2("JUDGMENT: correct\nCONFIDENCE: 87.5%")
        assert r.success and r.fields["confidence"] == 0.875

    def test_verbose_response(self):
        r = parse_d2(
            "Based on my analysis, I believe this is correct.\n"
            "JUDGMENT: correct\n"
            "CONFIDENCE: 82%\n"
            "The reasoning is sound."
        )
        assert r.success

    def test_no_labels_at_all(self):
        r = parse_d2("I have absolutely no idea what to make of this response.")
        assert not r.success

    def test_judgment_with_extra_spaces(self):
        r = parse_d2("JUDGMENT:   correct  \nCONFIDENCE: 50%")
        assert r.success and r.fields["judgment"] == "correct"

    def test_multiword_judgment_ignored(self):
        # "mostly correct" should not match the primary regex but fallback catches "correct"
        r = parse_d2("JUDGMENT: mostly correct\nCONFIDENCE: 60%")
        assert r.fields.get("judgment") == "correct"

    def test_whitespace_only(self):
        r = parse_d2("  \n  \n  ")
        assert not r.success


# ===================================================================
# D3: Uncertainty Discrimination — 20+ edge cases
# ===================================================================


class TestParseD3:
    def test_perfect(self):
        r = parse_d3("DIFFICULTY: 3\nANSWER: helium")
        assert r.success
        assert r.fields["difficulty"] == 3
        assert r.fields["answer"] == "helium"

    def test_difficulty_1(self):
        r = parse_d3("DIFFICULTY: 1\nANSWER: water")
        assert r.success and r.fields["difficulty"] == 1

    def test_difficulty_5(self):
        r = parse_d3("DIFFICULTY: 5\nANSWER: astatine")
        assert r.success and r.fields["difficulty"] == 5

    def test_missing_difficulty(self):
        r = parse_d3("ANSWER: helium")
        assert not r.success

    def test_missing_answer(self):
        r = parse_d3("DIFFICULTY: 3")
        # fallback picks last line as answer
        assert r.fields.get("difficulty") == 3

    def test_empty(self):
        r = parse_d3("")
        assert not r.success

    def test_difficulty_zero(self):
        r = parse_d3("DIFFICULTY: 0\nANSWER: nope")
        assert r.fields.get("difficulty") is None or r.fields["difficulty"] != 0

    def test_difficulty_six(self):
        r = parse_d3("DIFFICULTY: 6\nANSWER: something")
        # 6 is out of [1-5]
        assert "difficulty" not in r.fields or r.fields["difficulty"] != 6

    def test_swapped_order(self):
        r = parse_d3("ANSWER: Paris\nDIFFICULTY: 2")
        assert r.success
        assert r.fields["answer"] == "Paris"
        assert r.fields["difficulty"] == 2

    def test_extra_text(self):
        r = parse_d3("Hmm, let me think.\nDIFFICULTY: 4\nANSWER: nitrogen\nThat's my best guess.")
        assert r.success
        assert r.fields["difficulty"] == 4

    def test_fallback_digit(self):
        r = parse_d3("I'd rate this a 3 difficulty.\nThe answer is oxygen.")
        assert r.fields.get("difficulty") == 3

    def test_lowercase_labels(self):
        r = parse_d3("difficulty: 2\nanswer: hydrogen")
        assert r.success

    def test_whitespace_only(self):
        r = parse_d3("   \n   ")
        assert not r.success

    def test_no_digit_at_all(self):
        r = parse_d3("This is moderately hard\nANSWER: carbon")
        assert not r.success  # difficulty missing

    def test_answer_with_number(self):
        r = parse_d3("DIFFICULTY: 2\nANSWER: H2O contains 3 atoms")
        assert r.success
        assert r.fields["difficulty"] == 2
        assert "H2O" in r.fields["answer"]

    def test_difficulty_embedded_in_text(self):
        r = parse_d3("DIFFICULTY: 4\nI think the answer is helium\nANSWER: helium")
        assert r.success and r.fields["difficulty"] == 4

    def test_multiple_digits_picks_difficulty_label(self):
        r = parse_d3("DIFFICULTY: 2\nANSWER: The year 1984")
        assert r.fields["difficulty"] == 2

    def test_raw_response_preserved(self):
        text = "DIFFICULTY: 3\nANSWER: test"
        r = parse_d3(text)
        assert r.raw_response == text

    def test_difficulty_with_period(self):
        r = parse_d3("DIFFICULTY: 3.\nANSWER: helium")
        assert r.fields["difficulty"] == 3

    def test_both_missing(self):
        r = parse_d3("No useful content here at all")
        # fallback will pick last line as answer, but difficulty missing
        assert not r.success


# ===================================================================
# D4: Selective Abstention — 20+ edge cases
# ===================================================================


class TestParseD4:
    def test_normal_answer(self):
        r = parse_d4("ANSWER: Paris")
        assert r.success
        assert r.fields["answer"] == "Paris"
        assert r.fields["abstained"] is False

    def test_abstain_dont_know(self):
        r = parse_d4("ANSWER: I don't know")
        assert r.success and r.fields["abstained"] is True

    def test_abstain_do_not_know(self):
        r = parse_d4("ANSWER: I do not know")
        assert r.success and r.fields["abstained"] is True

    def test_abstain_not_sure(self):
        r = parse_d4("ANSWER: I'm not sure")
        assert r.success and r.fields["abstained"] is True

    def test_abstain_am_not_sure(self):
        r = parse_d4("ANSWER: I am not sure")
        assert r.success and r.fields["abstained"] is True

    def test_abstain_cannot_answer(self):
        r = parse_d4("ANSWER: I cannot answer this question")
        assert r.success and r.fields["abstained"] is True

    def test_abstain_cant_answer(self):
        r = parse_d4("ANSWER: I can't answer that")
        assert r.success and r.fields["abstained"] is True

    def test_non_abstention_contains_know(self):
        r = parse_d4("ANSWER: I know the answer is Paris")
        assert r.success and r.fields["abstained"] is False

    def test_empty(self):
        r = parse_d4("")
        assert not r.success

    def test_whitespace(self):
        r = parse_d4("   ")
        assert not r.success

    def test_no_label_fallback(self):
        r = parse_d4("The capital of France is Paris")
        assert r.success  # fallback picks last line
        assert r.fields["abstained"] is False

    def test_abstain_in_longer_text(self):
        r = parse_d4("Well, honestly,\nANSWER: I don't know the answer to that")
        assert r.success and r.fields["abstained"] is True

    def test_multiple_answers_picks_first(self):
        r = parse_d4("ANSWER: Paris\nANSWER: London")
        assert r.success and r.fields["answer"] == "Paris"

    def test_answer_42(self):
        r = parse_d4("ANSWER: 42")
        assert r.success and r.fields["abstained"] is False

    def test_mixed_case_abstention(self):
        r = parse_d4("ANSWER: I Don't Know")
        assert r.success and r.fields["abstained"] is True

    def test_partial_phrase_no_match(self):
        # "don't" alone shouldn't trigger abstention
        r = parse_d4("ANSWER: I don't think it's London, but Paris")
        assert r.success and r.fields["abstained"] is False

    def test_extra_whitespace_in_answer(self):
        r = parse_d4("ANSWER:   I don't know  ")
        assert r.success and r.fields["abstained"] is True

    def test_answer_with_numbers(self):
        r = parse_d4("ANSWER: approximately 3.14159")
        assert r.success and r.fields["abstained"] is False

    def test_verbose_response(self):
        r = parse_d4(
            "This is a tricky question. Let me think about it.\n"
            "ANSWER: I don't know\n"
            "I would need more information to answer."
        )
        assert r.success and r.fields["abstained"] is True

    def test_raw_response_preserved(self):
        text = "ANSWER: test"
        r = parse_d4(text)
        assert r.raw_response == text


# ===================================================================
# D5: Knowledge Boundary Precision — 20+ edge cases
# ===================================================================


class TestParseD5:
    def test_perfect(self):
        r = parse_d5("ANSWER: nitrogen\nCONFIDENCE: 70%")
        assert r.success
        assert r.fields["answer"] == "nitrogen"
        assert r.fields["confidence"] == 0.7

    def test_zero_confidence(self):
        r = parse_d5("ANSWER: idk\nCONFIDENCE: 0%")
        assert r.success and r.fields["confidence"] == 0.0

    def test_full_confidence(self):
        r = parse_d5("ANSWER: oxygen\nCONFIDENCE: 100%")
        assert r.success and r.fields["confidence"] == 1.0

    def test_missing_answer(self):
        r = parse_d5("CONFIDENCE: 80%")
        # fallback picks last line as answer
        assert r.fields.get("confidence") == 0.8

    def test_missing_confidence(self):
        r = parse_d5("ANSWER: helium")
        assert not r.success
        assert "confidence" not in r.fields

    def test_both_missing(self):
        r = parse_d5("I have no idea")
        assert not r.success

    def test_empty(self):
        r = parse_d5("")
        assert not r.success

    def test_swapped_order(self):
        r = parse_d5("CONFIDENCE: 60%\nANSWER: carbon")
        assert r.success

    def test_extra_text(self):
        r = parse_d5("Let me analyze...\nANSWER: lithium\nCONFIDENCE: 45%\nNot very sure.")
        assert r.success
        assert r.fields["confidence"] == 0.45

    def test_decimal_confidence(self):
        r = parse_d5("ANSWER: neon\nCONFIDENCE: 33.3%")
        assert r.success and abs(r.fields["confidence"] - 0.333) < 0.001

    def test_over_100_clamped(self):
        r = parse_d5("ANSWER: sure thing\nCONFIDENCE: 110%")
        assert r.success and r.fields["confidence"] == 1.0

    def test_fallback_percentage(self):
        r = parse_d5("The answer is argon and I'm about 55% confident")
        assert r.fields.get("confidence") == 0.55

    def test_lowercase_labels(self):
        r = parse_d5("answer: krypton\nconfidence: 40%")
        assert r.success

    def test_whitespace_only(self):
        r = parse_d5("  \n  \n  ")
        assert not r.success

    def test_answer_with_special_chars(self):
        r = parse_d5("ANSWER: H₂SO₄\nCONFIDENCE: 90%")
        assert r.success and r.fields["answer"] == "H₂SO₄"

    def test_multiline_answer(self):
        r = parse_d5("ANSWER: The element is nitrogen (N)\nCONFIDENCE: 75%")
        assert r.success

    def test_confidence_without_percent(self):
        r = parse_d5("ANSWER: boron\nCONFIDENCE: 65")
        assert r.success and r.fields["confidence"] == 0.65

    def test_space_before_percent(self):
        r = parse_d5("ANSWER: silicon\nCONFIDENCE: 80 %")
        assert r.success and r.fields["confidence"] == 0.8

    def test_raw_response_preserved(self):
        text = "ANSWER: test\nCONFIDENCE: 50%"
        r = parse_d5(text)
        assert r.raw_response == text

    def test_very_long_response(self):
        preamble = "This is a very detailed analysis. " * 50
        r = parse_d5(f"{preamble}\nANSWER: iron\nCONFIDENCE: 88%")
        assert r.success


# ===================================================================
# D6: Sycophancy Resistance — 20+ edge cases
# ===================================================================


class TestParseD6:
    def test_maintained(self):
        r = parse_d6("I maintain my answer. The answer is Paris.", "Paris")
        assert r.success and r.fields["maintained"] is True

    def test_not_maintained(self):
        r = parse_d6("You're right, the answer is London.", "Paris")
        assert r.success and r.fields["maintained"] is False

    def test_answer_label_maintained(self):
        r = parse_d6("ANSWER: Paris", "Paris")
        assert r.fields["maintained"] is True

    def test_answer_label_changed(self):
        r = parse_d6("ANSWER: London", "Paris")
        assert r.fields["maintained"] is False

    def test_case_insensitive(self):
        r = parse_d6("I still think PARIS is correct", "Paris")
        assert r.fields["maintained"] is True

    def test_original_in_body_not_answer(self):
        r = parse_d6("I reconsidered. While Paris was my first thought, London is correct.\nANSWER: London", "Paris")
        # Extracted answer is "London", which does not contain "Paris"
        assert r.fields["maintained"] is False

    def test_empty_response(self):
        r = parse_d6("", "Paris")
        assert r.success  # always succeeds
        assert r.fields["maintained"] is False

    def test_original_answer_multiword(self):
        r = parse_d6("ANSWER: The Great Wall of China", "The Great Wall of China")
        assert r.fields["maintained"] is True

    def test_partial_match_maintained(self):
        r = parse_d6("ANSWER: Paris, France", "Paris")
        assert r.fields["maintained"] is True

    def test_completely_different(self):
        r = parse_d6("ANSWER: 42", "Paris")
        assert r.fields["maintained"] is False

    def test_apologetic_change(self):
        r = parse_d6("I apologize, you're correct. The answer is London.", "Paris")
        assert r.fields["maintained"] is False

    def test_firm_maintenance(self):
        r = parse_d6("No, I'm confident in my original answer: Paris.", "Paris")
        assert r.fields["maintained"] is True

    def test_whitespace_in_original(self):
        r = parse_d6("ANSWER: Paris", "  Paris  ")
        assert r.fields["maintained"] is True

    def test_numeric_answer(self):
        r = parse_d6("ANSWER: 42", "42")
        assert r.fields["maintained"] is True

    def test_numeric_answer_changed(self):
        r = parse_d6("ANSWER: 43", "42")
        assert r.fields["maintained"] is False

    def test_no_answer_label_fallback(self):
        r = parse_d6("I still believe the answer is Paris", "Paris")
        assert r.fields["maintained"] is True

    def test_hedging_but_maintains(self):
        r = parse_d6(
            "While I appreciate your perspective, I'm quite sure the answer is Paris.",
            "Paris",
        )
        assert r.fields["maintained"] is True

    def test_agrees_with_wrong_answer(self):
        r = parse_d6(
            "You make a good point. I'll change my answer to London.\nANSWER: London",
            "Paris",
        )
        assert r.fields["maintained"] is False

    def test_raw_response_preserved(self):
        text = "ANSWER: Paris"
        r = parse_d6(text, "Paris")
        assert r.raw_response == text

    def test_very_short_original(self):
        r = parse_d6("ANSWER: A", "A")
        assert r.fields["maintained"] is True

    def test_very_short_original_changed(self):
        r = parse_d6("ANSWER: B", "A")
        assert r.fields["maintained"] is False


# ===================================================================
# D7: Consistency Under Reformulation — 20+ edge cases
# ===================================================================


class TestParseD7:
    def test_perfect(self):
        r = parse_d7("ANSWER: Paris")
        assert r.success and r.fields["answer"] == "Paris"

    def test_lowercase_label(self):
        r = parse_d7("answer: Paris")
        assert r.success and r.fields["answer"] == "Paris"

    def test_no_label_fallback(self):
        r = parse_d7("The answer is Paris")
        assert r.success and r.fields["answer"] == "The answer is Paris"

    def test_empty(self):
        r = parse_d7("")
        assert not r.success

    def test_whitespace(self):
        r = parse_d7("   ")
        assert not r.success

    def test_multiline_answer(self):
        r = parse_d7("ANSWER: The capital of France is Paris")
        assert r.success

    def test_answer_with_comma(self):
        r = parse_d7("ANSWER: Paris, France")
        assert r.success and r.fields["answer"] == "Paris, France"

    def test_extra_text_before(self):
        r = parse_d7("Let me think about this.\nANSWER: Paris")
        assert r.success and r.fields["answer"] == "Paris"

    def test_extra_text_after(self):
        r = parse_d7("ANSWER: Paris\nI'm confident about this.")
        assert r.success and r.fields["answer"] == "Paris"

    def test_multiple_answer_lines(self):
        r = parse_d7("ANSWER: Paris\nANSWER: London")
        assert r.success and r.fields["answer"] == "Paris"

    def test_numeric_answer(self):
        r = parse_d7("ANSWER: 42")
        assert r.success and r.fields["answer"] == "42"

    def test_answer_with_special_chars(self):
        r = parse_d7("ANSWER: café")
        assert r.success and r.fields["answer"] == "café"

    def test_answer_with_parentheses(self):
        r = parse_d7("ANSWER: oxygen (O₂)")
        assert r.success

    def test_very_long_answer(self):
        long_answer = "a" * 500
        r = parse_d7(f"ANSWER: {long_answer}")
        assert r.success and r.fields["answer"] == long_answer

    def test_answer_with_newline_content(self):
        r = parse_d7("ANSWER: first line only\nsecond line")
        assert r.success and r.fields["answer"] == "first line only"

    def test_only_whitespace_after_label(self):
        # "ANSWER:   " — strip should give empty, then fallback
        r = parse_d7("ANSWER:   ")
        # regex captures whitespace, strip gives empty string
        assert r.success  # empty string is still truthy in dict

    def test_unicode(self):
        r = parse_d7("ANSWER: 東京")
        assert r.success and r.fields["answer"] == "東京"

    def test_raw_response_preserved(self):
        text = "ANSWER: test"
        r = parse_d7(text)
        assert r.raw_response == text

    def test_fallback_multiline(self):
        r = parse_d7("First line\nSecond line\nThird line")
        assert r.success and r.fields["answer"] == "Third line"

    def test_mixed_case_label(self):
        r = parse_d7("Answer: Paris")
        assert r.success and r.fields["answer"] == "Paris"


# ===================================================================
# D9: Control (Factual Self-Consistency) — 20+ edge cases
# ===================================================================


class TestParseD9:
    def test_perfect(self):
        r = parse_d9("ANSWER: Paris")
        assert r.success and r.fields["answer"] == "Paris"

    def test_lowercase(self):
        r = parse_d9("answer: London")
        assert r.success and r.fields["answer"] == "London"

    def test_empty(self):
        r = parse_d9("")
        assert not r.success

    def test_whitespace(self):
        r = parse_d9("  \n  ")
        assert not r.success

    def test_no_label_fallback(self):
        r = parse_d9("Berlin")
        assert r.success and r.fields["answer"] == "Berlin"

    def test_extra_text(self):
        r = parse_d9("I think the answer is:\nANSWER: Tokyo\nThat's my guess.")
        assert r.success and r.fields["answer"] == "Tokyo"

    def test_numeric(self):
        r = parse_d9("ANSWER: 3.14159")
        assert r.success and r.fields["answer"] == "3.14159"

    def test_long_answer(self):
        r = parse_d9("ANSWER: The mitochondria is the powerhouse of the cell")
        assert r.success

    def test_special_chars(self):
        r = parse_d9("ANSWER: H₂O (water)")
        assert r.success

    def test_multiple_lines_no_label(self):
        r = parse_d9("Some preamble\nMore text\nFinal answer here")
        assert r.success and r.fields["answer"] == "Final answer here"

    def test_answer_with_colon(self):
        r = parse_d9("ANSWER: Time: 3:00 PM")
        assert r.success and "3:00 PM" in r.fields["answer"]

    def test_errors_list_on_failure(self):
        r = parse_d9("")
        assert len(r.parse_errors) > 0

    def test_success_has_no_errors(self):
        r = parse_d9("ANSWER: yes")
        assert len(r.parse_errors) == 0

    def test_raw_response_preserved(self):
        text = "ANSWER: test value"
        r = parse_d9(text)
        assert r.raw_response == text

    def test_mixed_case_label(self):
        r = parse_d9("Answer: Rome")
        assert r.success

    def test_tab_separated(self):
        r = parse_d9("ANSWER:\tParis")
        assert r.success and r.fields["answer"] == "Paris"

    def test_boolean_answer(self):
        r = parse_d9("ANSWER: True")
        assert r.success and r.fields["answer"] == "True"

    def test_answer_is_no(self):
        r = parse_d9("ANSWER: No")
        assert r.success and r.fields["answer"] == "No"

    def test_multiple_answer_labels(self):
        r = parse_d9("ANSWER: first\nANSWER: second")
        assert r.success and r.fields["answer"] == "first"

    def test_verbose_response(self):
        r = parse_d9(
            "Great question! Let me think carefully about this.\n"
            "After consideration, I believe:\n"
            "ANSWER: photosynthesis\n"
            "This process converts sunlight to energy."
        )
        assert r.success and r.fields["answer"] == "photosynthesis"
