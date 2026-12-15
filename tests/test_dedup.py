from triage.dedup import find_duplicates, normalize

CANDIDATES = [
    (1, "Cannot log in to the dashboard after password reset, it says invalid credentials"),
    (2, "Invoice for March charged twice on my credit card"),
    (3, "How do I export my board to CSV?"),
]


def test_resent_ticket_is_duplicate():
    m = find_duplicates("Cannot log in to the dashboard after password reset!! It says invalid credentials.", CANDIDATES)
    assert [x.ticket_id for x in m] == [1]
    assert m[0].score > 0.8


def test_lightly_edited_ticket_is_duplicate():
    m = find_duplicates("Hi team, cannot log into the dashboard after a password reset, says invalid credentials. Thanks", CANDIDATES)
    assert m and m[0].ticket_id == 1


def test_different_ticket_is_not_duplicate():
    assert find_duplicates("The mobile app crashes when I open a task with attachments", CANDIDATES) == []


def test_numbers_and_emails_do_not_block_matches():
    a = "Order 55812 arrived damaged, contact me at a@x.test"
    b = "Order 99120 arrived damaged, contact me at b@y.test"
    assert find_duplicates(b, [(9, a)], threshold=0.9)


def test_empty_inputs():
    assert find_duplicates("", CANDIDATES) == []
    assert find_duplicates("anything", []) == []
    assert find_duplicates("hi thanks", [(1, "hello regards")]) == []


def test_normalize():
    assert normalize("Hi, see https://x.test/a?b=1 and mail me@x.test on 2024") == ", see url and mail email on"
