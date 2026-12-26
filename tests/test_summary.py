"""Summary length parsing and the faithfulness/coverage guard of the demo engine (no model needed)."""
from urdu_llm.demo.engine import extractive_summary, guard_summary, summary_prompt, summary_request

TEXT = ("مطالعہ انسانی ذہن کی نشوونما اور فکری وسعت کے لیے نہایت ضروری ہے۔ "
        "کتابیں نہ صرف ہمیں ماضی کے تجربات اور تاریخ سے آگاہ کرتی ہیں بلکہ مستقبل کے چیلنجز کا سامنا کرنے کا شعور بھی دیتی ہیں۔ "
        "جو قومیں مطالعے کو اپنا شعار بناتی ہیں، وہ علم و تحقیق کے میدان میں ہمیشہ ترقی کرتی ہیں۔ "
        "آج کے ڈیجیٹل دور میں معیاری کتب بینی کی عادت انسان کو سطحی سوچ سے بچا کر گہرائی اور تدبر عطا کرتی ہے۔ "
        "اس لیے ہر فرد کو چاہیے کہ وہ روزانہ کچھ وقت مطالعے کے لیے ضرور نکالے تاکہ ایک باشعور معاشرہ تشکیل پا سکے۔")


def test_requested_length_is_parsed():
    assert summary_request(summary_prompt(TEXT, 1))[1] == 1
    assert summary_request(summary_prompt(TEXT, 3))[1] == 3
    assert summary_request("اس متن کا خلاصہ 4 سطروں میں لکھیں:\n\n" + TEXT)[1] == 4
    assert summary_request("Summarize in two sentences:\n\n" + TEXT)[1] == 2
    assert summary_request("Summarize in 10 lines:\n\n" + TEXT)[1] == 5   # capped at the text's sentences
    assert summary_request("پاکستان کا دارالحکومت کیا ہے؟") is None


def test_english_text_gets_english_instruction():
    assert summary_prompt("The library reopened. Visitors doubled.", 1).startswith("Summarize")


def test_extractive_summary_covers_whole_text():
    out = extractive_summary(TEXT, 2)
    assert "مطالعہ انسانی ذہن" in out and "ہر فرد" in out          # topic + conclusion, not just the opening


def test_guard_replaces_lead_copy_and_invention():
    lead = "مطالعہ انسانی ذہن کے لیے ضروری ہے۔ کتابیں ہمیں ماضی کے تجربات سے آگاہ کرتی ہیں۔"
    text, note = guard_summary(summary_prompt(TEXT, 2), lead)
    assert note == "extractive"
    text, note = guard_summary(summary_prompt(TEXT, 1), "جنرل مشرف نے بھارت میں نئی پالیسی کا اعلان کیا۔")
    assert note == "extractive" and "مشرف" not in text


def test_guard_ignores_non_summaries():
    assert guard_summary("کے ٹو کی بلندی کتنی ہے؟", "8611 میٹر") == ("8611 میٹر", None)
