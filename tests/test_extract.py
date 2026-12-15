from triage.parsing.extract import (
    analyze_sentiment,
    detect_product_area,
    extract,
    extract_errors,
    extract_operating_systems,
    extract_reproduction_steps,
    extract_stack_traces,
    extract_versions,
)

PY_TRACE = """Traceback (most recent call last):
  File "/app/export.py", line 88, in write_rows
    fh.write(row)
PermissionError: [Errno 13] Permission denied: 'out.csv'"""

JAVA_TRACE = """Exception in thread "main" java.lang.NullPointerException: ws is null
    at com.acme.sync.SyncManager.start(SyncManager.java:142)
    at com.acme.App.main(App.java:57)
Caused by: java.io.IOException: closed
    ... 3 more"""

JS_TRACE = """TypeError: Cannot read properties of undefined (reading 'id')
    at renderCard (https://app.example.com/static/board.js:120:17)
    at Array.map (<anonymous>)"""


def test_python_stack_trace_and_error():
    text = f"It fails when exporting.\n\n{PY_TRACE}\n\nPlease help."
    traces = extract_stack_traces(text)
    assert traces == [PY_TRACE]
    assert any(e.startswith("PermissionError") for e in extract_errors(text))


def test_java_stack_trace_including_caused_by():
    traces = extract_stack_traces("Log:\n" + JAVA_TRACE + "\n\nthanks")
    assert len(traces) == 1
    assert "Caused by: java.io.IOException" in traces[0]
    assert traces[0].endswith("... 3 more")


def test_js_trace_starts_at_first_frame():
    traces = extract_stack_traces(JS_TRACE)
    assert len(traces) == 1 and "board.js:120:17" in traces[0]


def test_single_at_line_is_not_a_trace():
    assert extract_stack_traces("meet me at Main Street (the cafe)") == []


def test_errors_http_and_quoted_message():
    text = 'The API returns HTTP 429 Too Many Requests. Error message: "Quota exceeded for project"'
    errors = extract_errors(text)
    assert "HTTP 429 Too Many Requests" in errors
    assert "Quota exceeded for project" in errors


def test_error_codes():
    errors = extract_errors("Install failed with error code 0x80070005 and ERR_CONNECTION_RESET")
    assert any("0x80070005" in e for e in errors)
    assert "ERR_CONNECTION_RESET" in errors


def test_versions_keep_product_names_and_skip_prices_and_ips():
    text = "Paid 12.50 for it. App version 4.2.1, Chrome 120.0.6099.109, node v18.17.0, server 10.0.0.1"
    versions = extract_versions(text)
    assert "App 4.2.1" in versions
    assert "Chrome 120.0.6099.109" in versions
    assert "node 18.17.0" in versions
    assert not any("12.50" in v for v in versions)
    assert not any("10.0.0.1" in v for v in versions)


def test_versions_dedupe_by_number():
    versions = extract_versions("After updating to 4.3.0 the Desktop 4.3.0 build fails. Install 4.3.0 over 4.2.1")
    assert versions.count("Desktop 4.3.0") == 1
    assert sum("4.3.0" in v for v in versions) == 1


def test_operating_systems_prefer_specific():
    oses = extract_operating_systems("Works on Windows 10 but not Windows 11; also macOS 14.2 and Ubuntu 22.04 LTS")
    assert "Windows 10" in oses and "Windows 11" in oses
    assert "macOS 14.2" in oses
    assert "Ubuntu 22.04 LTS" in oses
    assert "Windows" not in oses


def test_repro_steps_under_header():
    text = "Bug.\n\nSteps to reproduce:\n1. Open board\n2. Click Export\n3. Open file\n\nExpected: rows"
    assert extract_reproduction_steps(text) == ["Open board", "Click Export", "Open file"]


def test_repro_steps_markdown_headers_and_bullets():
    assert extract_reproduction_steps("## Steps to reproduce\n- Install\n- Launch\n\n## Log") == ["Install", "Launch"]
    assert extract_reproduction_steps("**Steps to reproduce**\n1. Install\n2. Launch\n\n**Log**") == ["Install", "Launch"]


def test_repro_steps_none_for_prose():
    assert extract_reproduction_steps("I opened the app and it crashed.") == []


def test_sentiment_negative_positive_neutral_and_negation():
    assert analyze_sentiment("This is unacceptable!!! Third time I report this, I am FURIOUS").label == "negative"
    assert analyze_sentiment("Thank you, the new export is great and really helpful").label == "positive"
    assert analyze_sentiment("How do I change the time zone of a project?").label == "neutral"
    assert analyze_sentiment("not happy").score < 0


def test_product_area():
    area, scores = detect_product_area("I can't log in, password reset link does not work and 2FA code is rejected")
    assert area == "authentication"
    assert scores["authentication"] >= 3


def test_product_area_ignores_stack_trace_package_names():
    text = "The app crashed.\n" + JAVA_TRACE
    assert extract(text).product_area != "data and sync"


def test_extract_to_dict_is_json_ready():
    import json

    d = extract("Login fails on iOS 17.2 with error code 401").to_dict()
    json.dumps(d)
    assert d["sentiment"]["label"] in {"negative", "neutral", "positive"}
    assert "iOS 17.2" in d["operating_systems"]
