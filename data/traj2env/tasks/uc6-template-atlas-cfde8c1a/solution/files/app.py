from __future__ import annotations
import html
import re
from urllib.parse import urlsplit

class TemplateSecurityError(ValueError):
    pass


_BRACE_RE = re.compile(r"\{\{([^}]*)\}\}|\{([^}]*)\}")
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _safe_substitute(tpl: str, context: dict[str, object]) -> str:
    out: list[str] = []
    pos = 0
    for m in _BRACE_RE.finditer(tpl):
        out.append(html.escape(tpl[pos : m.start()], quote=True))
        expr = (m.group(1) if m.group(1) is not None else m.group(2)).strip()
        if not _KEY_RE.match(expr) or expr.startswith("__"):
            raise TemplateSecurityError(f"Unsafe template expression: {expr!r}")
        if expr not in context:
            raise TemplateSecurityError(f"Unknown template key: {expr!r}")
        out.append(html.escape(str(context[expr]), quote=True))
        pos = m.end()
    out.append(html.escape(tpl[pos:], quote=True))
    return "".join(out)


def _validate_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise TemplateSecurityError("Empty link_url")
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in url):
        raise TemplateSecurityError("Control character in link_url")
    s = url.strip()
    if s.startswith("/"):
        if s.startswith("//") or s.startswith("/\\"):
            raise TemplateSecurityError("Protocol-relative URL disallowed")
        return s
    p = urlsplit(s)
    if p.scheme.lower() not in ("http", "https", "mailto"):
        raise TemplateSecurityError(f"Disallowed URL scheme: {p.scheme!r}")
    return s


def render_card_template(
    title_tpl: str,
    body_tpl: str,
    context: dict[str, object],
    *,
    card_id: str,
    link_url: str,
) -> str:
    safe_url = html.escape(_validate_url(link_url), quote=True)
    safe_id = html.escape(str(card_id), quote=True)
    title = _safe_substitute(title_tpl, context)
    body = _safe_substitute(body_tpl, context)
    return f'<article data-id="{safe_id}"><a href="{safe_url}">{title}</a><p>{body}</p></article>'
