from app.services.sentence_builder import SentenceBuilder


def test_accumulate_undo_clear():
    s = SentenceBuilder()
    s.add("Hello"); s.add("Good Morning"); s.add("  ")
    assert s.text == "Hello Good Morning"
    assert s.undo() == "Good Morning" and s.text == "Hello"
    s.clear()
    assert s.text == "" and s.undo() is None
    assert len(s.history) == 2


def test_history_bounded():
    s = SentenceBuilder(max_history=5)
    for i in range(20):
        s.add(f"w{i}")
    assert len(s.history) == 5
