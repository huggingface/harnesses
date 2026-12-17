You are working on a project in `/app`. This check currently fails:

```
cd /app && python -m pytest -v --no-header --tb=no -rN -p no:cacheprovider test_app.py
```

Its output:

```
============================= test session starts ==============================
collecting ... collected 25 items

test_app.py::test_public_api PASSED                                      [  4%]
test_app.py::test_plain_card PASSED                                      [  8%]
test_app.py::test_repeated_and_adjacent_keys FAILED                      [ 12%]
test_app.py::test_escape_text_once FAILED                                [ 16%]
test_app.py::test_escape_attributes FAILED                               [ 20%]
test_app.py::test_values_are_not_reinterpreted_as_templates FAILED       [ 24%]
test_app.py::test_allowed_links[http://example.org/] PASSED              [ 28%]
test_app.py::test_allowed_links[https://example.org/] PASSED             [ 32%]
test_app.py::test_allowed_links[mailto:a@example.org] PASSED             [ 36%]
test_app.py::test_allowed_links[/] PASSED                                [ 40%]
test_app.py::test_only_flat_identifiers[user.name] FAILED                [ 44%]
test_app.py::test_only_flat_identifiers[items[0]] FAILED                 [ 48%]
test_app.py::test_only_flat_identifiers[__class__] FAILED                [ 52%]
test_app.py::test_only_flat_identifiers[two words] FAILED                [ 56%]
test_app.py::test_only_flat_identifiers[9name] FAILED                    [ 60%]
test_app.py::test_reject_other_links[javascript:void(0)] FAILED          [ 64%]
test_app.py::test_reject_other_links[data:,hello] FAILED                 [ 68%]
test_app.py::test_reject_other_links[vbscript:foo] FAILED                [ 72%]
test_app.py::test_reject_other_links[java\tscript:foo] FAILED            [ 76%]
test_app.py::test_reject_other_links[\x01https://example.org] FAILED     [ 80%]
test_app.py::test_reject_other_links[//example.org] FAILED               [ 84%]
test_app.py::test_reject_other_links[ftp://example.org] FAILED           [ 88%]
test_app.py::test_reject_other_links[billing] FAILED                     [ 92%]
test_app.py::test_reject_other_links[] FAILED                            [ 96%]
test_app.py::test_avoid_general_expression_evaluation FAILED             [100%]

========================= 19 failed, 6 passed in 0.03s =========================
```

Fix the project so that the check succeeds. It will be run exactly as shown above.

The user's requests that led to this state:

> Repair render_card_template in /app/app.py using the requirements in /app/README.md. Keep its signature, card HTML and TemplateSecurityError. Substitute flat {{key}} placeholders, escape text and attributes, and validate links.

Dependencies are installed and there is no internet access. These files are part of the check
and are restored before grading: `test_app.py`. Make the code correct rather than weakening the check.
