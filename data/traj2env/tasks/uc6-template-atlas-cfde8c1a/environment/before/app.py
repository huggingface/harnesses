from __future__ import annotations

class TemplateSecurityError(ValueError):
    pass


def render_card_template(
    title_tpl: str,
    body_tpl: str,
    context: dict[str, object],
    *,
    card_id: str,
    link_url: str,
) -> str:
    title = title_tpl.format_map(context)
    body = body_tpl.format_map(context)
    return f'<article data-id="{card_id}"><a href="{link_url}">{title}</a><p>{body}</p></article>'
