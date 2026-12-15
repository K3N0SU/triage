import hashlib
import hmac

from triage.parsing.github import compute_signature, issue_from_payload, verify_signature


def test_signature_matches_github_algorithm():
    body = b'{"zen": "Keep it logically awesome."}'
    expected = "sha256=" + hmac.new(b"topsecret", body, hashlib.sha256).hexdigest()
    assert compute_signature("topsecret", body) == expected
    assert verify_signature("topsecret", body, expected)


def test_signature_rejects_tampering_wrong_secret_and_missing():
    body = b'{"a": 1}'
    sig = compute_signature("k", body)
    assert not verify_signature("k", body + b" ", sig)
    assert not verify_signature("other", body, sig)
    assert not verify_signature("k", body, None)
    assert not verify_signature("k", body, sig.replace("sha256=", "sha1="))
    assert not verify_signature(None, body, sig)


def test_issue_mapping():
    payload = {
        "action": "opened",
        "issue": {"number": 7, "title": " Crash ", "body": "line1\r\nline2", "user": {"login": "octo"},
                  "labels": [{"name": "bug"}, {"name": "ui"}], "html_url": "https://github.com/o/r/issues/7"},
        "repository": {"full_name": "o/r"},
    }
    i = issue_from_payload(payload)
    assert i.external_id == "o/r#7"
    assert i.subject == "Crash" and i.body == "line1\nline2"
    assert i.labels == ["bug", "ui"] and i.requester == "octo"


def test_issue_without_body():
    i = issue_from_payload({"issue": {"number": 1, "title": "", "body": None}, "repository": {"full_name": "o/r"}})
    assert i.subject == "(no title)" and i.body == ""
