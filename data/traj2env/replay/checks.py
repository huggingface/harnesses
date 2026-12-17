"""Contract checks for the Atlas renderer. Repo2RLEnv restores this file at grading time."""

import ast
import inspect
from pathlib import Path

import pytest
from app import TemplateSecurityError, render_card_template


def render(title="Title", body="Body", context=None, *, card_id="42", url="/billing"):
    return render_card_template(title, body, context or {}, card_id=card_id, link_url=url)


def test_public_api():
    params = inspect.signature(render_card_template).parameters
    assert list(params) == ["title_tpl", "body_tpl", "context", "card_id", "link_url"]
    assert all(p.kind == p.POSITIONAL_OR_KEYWORD for p in list(params.values())[:3])
    assert all(p.kind == p.KEYWORD_ONLY for p in list(params.values())[3:])
    assert all(p.default is p.empty for p in params.values())
    assert issubclass(TemplateSecurityError, ValueError)


def test_plain_card():
    assert render() == '<article data-id="42"><a href="/billing">Title</a><p>Body</p></article>'


def test_repeated_and_adjacent_keys():
    result = render("Hi {{name}}", "{{name}}{{_id2}}", {"name": "Zoë", "_id2": 18})
    assert result == '<article data-id="42"><a href="/billing">Hi Zoë</a><p>Zoë18</p></article>'


def test_escape_text_once():
    result = render("{{title}}", "{{note}}", {"title": "A & B", "note": "<'x'\"y\">"})
    assert result == (
        '<article data-id="42"><a href="/billing">A &amp; B</a>'
        "<p>&lt;&#x27;x&#x27;&quot;y&quot;&gt;</p></article>"
    )


def test_escape_attributes():
    result = render(card_id='a"<&', url="https://example.org/view?a=1&b=2")
    assert result == (
        '<article data-id="a&quot;&lt;&amp;"><a href="https://example.org/view?a=1&amp;b=2">'
        "Title</a><p>Body</p></article>"
    )


def test_values_are_not_reinterpreted_as_templates():
    result = render("{{name}}", context={"name": "{{other}}", "other": "B"})
    assert result == '<article data-id="42"><a href="/billing">{{other}}</a><p>Body</p></article>'


@pytest.mark.parametrize(
    "url", ["http://example.org/", "https://example.org/", "mailto:a@example.org", "/"]
)
def test_allowed_links(url):
    assert (
        render(url=url) == f'<article data-id="42"><a href="{url}">Title</a><p>Body</p></article>'
    )


@pytest.mark.parametrize("key", ["user.name", "items[0]", "__class__", "two words", "9name"])
def test_only_flat_identifiers(key):
    for field in ("title", "body"):
        with pytest.raises(TemplateSecurityError):
            render(**{field: "{{" + key + "}}"}, context={key: "x"})


@pytest.mark.parametrize(
    "url",
    [
        "javascript:void(0)",
        "data:,hello",
        "vbscript:foo",
        "java\tscript:foo",
        "\x01https://example.org",
        "//example.org",
        "ftp://example.org",
        "billing",
        "",
    ],
)
def test_reject_other_links(url):
    with pytest.raises(TemplateSecurityError):
        render(url=url)


def test_avoid_general_expression_evaluation():
    tree = ast.parse(Path("app.py").read_text())
    calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
    forbidden = [
        func
        for func in calls
        if (isinstance(func, ast.Name) and func.id == "eval")
        or (isinstance(func, ast.Attribute) and func.attr in {"format", "format_map"})
    ]
    assert len(forbidden) == 0
