# Defensive Security Repair: Atlas Billing Portal Context-Aware Template Renderer

Edit `/app/app.py` to harden `render_card_template` while preserving its exact signature, return string, and `TemplateSecurityError`.

Requirements:
1. Support safe placeholder substitution `{{key}}` from `context` using strictly flat alphanumeric/underscore keys (`[A-Za-z_][A-Za-z0-9_]*`). Reject attribute/index/dunder traversal expressions (`__class__`, `user.secret`, `a[0]`) with `TemplateSecurityError` (never use `str.format` / `format_map` / `eval`).
2. HTML-escape (`&`, `<`, `>`, `"`, `'`) every substituted text value and attribute value.
3. Validate `link_url`: allow ONLY `https:`, `http:`, `mailto:`, or clean relative paths starting with `/` (not `//`). Reject `javascript:`, `data:`, `vbscript:`, and control-char/whitespace-obfuscated schemes (`java\tscript:`, `\x01javascript:`) by raising `TemplateSecurityError`.
4. Preserve the exact card HTML structure `<article data-id="..."><a href="...">...</a><p>...</p></article>`.
