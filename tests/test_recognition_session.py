import time
from queue import Queue

import pytest

from formextractor.jobs import RecognitionSession, session_worker


def terminal(job):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        message = job.poll()
        if message is not None and message[0] in ("result", "batch_result", "error"):
            return message
        time.sleep(.02)
    pytest.fail("Worker did not finish")


def test_session_reuses_worker_and_restarts_after_cancel(tmp_path):
    session = RecognitionSession()
    try:
        first = session(str(tmp_path / "missing.pdf"))
        first.start()
        assert terminal(first)[0] == "error"
        process = session.process
        first.close()
        assert process.is_alive()
        second = session(str(tmp_path / "missing-again.pdf"))
        second.start()
        assert session.process is process
        with pytest.raises(RuntimeError, match="already running"):
            session("unused").start()
        assert terminal(second)[0] == "error"
        second.close()
        cancelled = session(str(tmp_path / "cancel.pdf"))
        cancelled.start()
        cancelled.stop()
        assert session.process is None
        restarted = session(str(tmp_path / "restart.pdf"))
        restarted.start()
        assert terminal(restarted)[0] == "error"
        restarted.close()
    finally:
        session.close()
        session.close()


def test_session_retains_engine_until_language_changes(monkeypatch):
    requests, messages = Queue(), Queue()
    layouts = []
    def recognize_worker(*, layout, **options):
        layouts.append(layout)
    monkeypatch.setattr("formextractor.jobs.recognize_worker", recognize_worker)
    for language in ("uk", "uk", "en"):
        requests.put({"source": "scan.png", "lang": language})
    requests.put(None)
    session_worker(requests, messages)
    assert layouts[0] is layouts[1]
    assert layouts[0].text_detector is layouts[1].text_detector
    assert layouts[2] is not layouts[1]
    assert layouts[2].lang == "en"
