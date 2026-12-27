import pytest

gr = pytest.importorskip("gradio")


def test_theme_can_be_compared_with_builtin_themes():
    """gradio's launch() does this comparison and used to crash on plain-string fonts."""
    from urdu_llm.demo.style import make_theme

    mine = make_theme().to_dict()
    for builtin in (gr.themes.Default(), gr.themes.Base(), gr.themes.Soft(), gr.themes.Glass()):
        assert mine != builtin.to_dict()
