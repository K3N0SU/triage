from triage.parsing.email_parser import clean_body, html_to_text, parse_email, strip_quoted_reply, strip_signature


def test_plain_message_headers_and_body():
    raw = (
        "From: Jane Doe <Jane@Example.com>\nTo: support@acme.test\nSubject: Re: RE: Fwd: Login broken\n"
        "Message-ID: <abc@example.com>\nIn-Reply-To: <orig@acme.test>\nReferences: <root@acme.test> <orig@acme.test>\n\n"
        "Login is broken since this morning.\n"
    )
    p = parse_email(raw)
    assert p.subject == "Login broken"
    assert p.sender == "jane@example.com" and p.sender_name == "Jane Doe"
    assert p.to == ["support@acme.test"]
    assert p.message_id == "<abc@example.com>"
    assert p.thread_ids == ["<root@acme.test>", "<orig@acme.test>"]
    assert p.body == "Login is broken since this morning."


def test_multipart_alternative_prefers_plain_text():
    raw = """From: a@b.test
Subject: hello
Content-Type: multipart/alternative; boundary="x"

--x
Content-Type: text/plain; charset=utf-8

plain version
--x
Content-Type: text/html; charset=utf-8

<p>html version</p>
--x--
"""
    assert parse_email(raw).body == "plain version"


def test_html_only_message_is_converted():
    raw = """From: a@b.test
Subject: hi
Content-Type: text/html; charset=utf-8

<html><head><style>p{color:red}</style></head><body><p>First&nbsp;line</p><ul><li>one</li><li>two</li></ul>
<blockquote>old quoted mail</blockquote></body></html>
"""
    body = parse_email(raw).body
    assert "First" in body and "line" in body
    assert "- one" in body and "- two" in body
    assert "color:red" not in body and "old quoted mail" not in body


def test_attachments_listed_not_inlined():
    raw = """From: a@b.test
Subject: logs
Content-Type: multipart/mixed; boundary="m"

--m
Content-Type: text/plain

see attached
--m
Content-Type: application/octet-stream
Content-Disposition: attachment; filename="app.log"
Content-Transfer-Encoding: base64

aGVsbG8=
--m--
"""
    p = parse_email(raw)
    assert p.body == "see attached"
    assert p.attachments == ["app.log"]


def test_quoted_printable_latin1():
    raw = (
        "From: a@b.test\nSubject: =?iso-8859-1?q?Pr=FCfung?=\nMIME-Version: 1.0\n"
        "Content-Type: text/plain; charset=iso-8859-1\nContent-Transfer-Encoding: quoted-printable\n\n"
        "Gr=FC=DFe, die App st=FCrzt ab.\n"
    )
    p = parse_email(raw.encode("latin-1"))
    assert p.subject == "Prüfung"
    assert "stürzt" in p.body


def test_strip_gmail_style_quote():
    text = "New info here.\n\nOn Tue, 3 Jun 2025 at 10:02, Support <s@acme.test> wrote:\n> old\n> older"
    assert strip_quoted_reply(text) == "New info here."


def test_strip_wrapped_on_wrote_line():
    text = "Answer.\n\nOn Tue, 3 Jun 2025 at 10:02, Support Team <support@acme.test>\nwrote:\n> old"
    assert strip_quoted_reply(text) == "Answer."


def test_strip_outlook_header_block():
    text = "Still broken.\n\nFrom: Support <s@acme.test>\nSent: Monday, June 2, 2025 9:00 AM\nTo: me\nSubject: RE: x\n\nold text"
    assert strip_quoted_reply(text) == "Still broken."


def test_outlook_from_without_sent_is_kept():
    text = "From: my manager I heard the export is broken.\nCan you check?"
    assert strip_quoted_reply(text) == text


def test_inline_quotes_removed_but_answers_kept():
    text = "> do you see an error?\nYes, error 500.\n> which browser?\nFirefox 121."
    assert strip_quoted_reply(text) == "Yes, error 500.\nFirefox 121."


def test_original_message_separator():
    assert strip_quoted_reply("ok\n-----Original Message-----\nFrom: x") == "ok"


def test_signature_delimiter_and_mobile_footer():
    assert strip_signature("Body text\n-- \nJane\nACME Corp") == "Body text"
    assert strip_signature("Body text\n\nSent from my iPhone") == "Body text"


def test_sign_off_with_short_lines_removed():
    text = "The VPN drops every 10 minutes.\n\nBest regards,\nTom Okafor\nIT Coordinator\n+44 20 7946 0000"
    assert strip_signature(text) == "The VPN drops every 10 minutes."


def test_sign_off_in_middle_is_kept():
    text = "Thanks,\nfor the quick fix last time. Now the export fails again with error 500 when I open a large board and click export."
    assert strip_signature(text) == text


def test_clean_body_combined():
    text = "Hi,\r\n\r\nExport fails.\r\n\r\nThanks,\r\nAna\r\n\r\nOn Mon, 1 Jan 2024, Bot <b@x.test> wrote:\r\n> hi"
    assert clean_body(text) == "Hi,\n\nExport fails."


def test_html_to_text_entities():
    assert html_to_text("a &amp; b<br>c") == "a & b\nc"
