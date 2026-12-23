"""Run recognition outside the UI process; only serialized results cross back."""

import multiprocessing
from queue import Empty

from .areas import RecognitionArea, recognize_batch
from .pipeline import extract_document
from .recognition import FieldRecognizer
from .settings import candidate_threshold as validate_threshold


def recognize_worker(
    source: str, messages, lang: str = "en", *, areas=None, sources=None, mask="*",
    save_areas=False, layout=None, candidate_threshold=None,
) -> None:
    try:
        if layout is None:
            layout = FieldRecognizer(lang=lang)
        if isinstance(layout, FieldRecognizer):
            layout.candidate_threshold = (
                validate_threshold(candidate_threshold) if candidate_threshold is not None else None
            )
        if areas is not None:
            result = recognize_batch(
                source,
                sources or [],
                [RecognitionArea.model_validate(area) for area in areas],
                mask,
                language=lang,
                layout=layout,
                save_areas=save_areas,
                on_section=lambda name: messages.put(("section_progress", name)),
                on_file=lambda filename: messages.put(("progress", filename)),
                on_row=lambda row: messages.put(("row_result", row.model_dump_json())),
                on_table=lambda name, table: messages.put(
                    ("table_result", (name, table.model_dump_json()))
                ),
            )
            messages.put(("batch_result", result.model_dump_json()))
            return
        result = extract_document(source, layout=layout)
        messages.put(("result", result.model_dump_json()))
    except Exception as exc:
        messages.put(("error", str(exc)))


def session_worker(requests, messages):
    """Retain one language's models; changing language releases the old engine."""
    layout = None
    while True:
        request = requests.get()
        if request is None:
            return
        try:
            language = request.get("lang", "en")
            if layout is None or layout.lang != language:
                layout = None
                layout = FieldRecognizer(lang=language)
            recognize_worker(messages=messages, layout=layout, **request)
        except Exception as exc:
            messages.put(("error", str(exc)))


class RecognitionSession:
    """One reusable OCR process owned by a desktop window."""

    def __init__(self):
        self.process = None
        self.requests = None
        self.messages = None
        self.active = False

    def __call__(self, source, **options):
        return SessionJob(self, {"source": source, **options})

    def submit(self, request):
        if self.active:
            raise RuntimeError("A recognition job is already running")
        if self.process is None or not self.process.is_alive():
            self.close()
            context = multiprocessing.get_context("spawn")
            self.requests, self.messages = context.Queue(), context.Queue()
            self.process = context.Process(
                target=session_worker, args=(self.requests, self.messages), daemon=True,
            )
            self.process.start()
        self.active = True
        self.requests.put(request)

    def close(self):
        if self.process is not None:
            if self.process.pid is not None:
                if self.process.is_alive():
                    self.process.terminate()
                self.process.join(timeout=1)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(timeout=1)
            self.process.close()
            self.process = None
        for channel in (self.requests, self.messages):
            if channel is not None:
                channel.cancel_join_thread()
                channel.close()
        self.requests = self.messages = None
        self.active = False


class SessionJob:
    def __init__(self, session, request):
        self.session, self.request = session, request
        self.done = False
        self.started = False
        self.closed = False

    def start(self):
        self.session.submit(self.request)
        self.started = True

    def poll(self):
        if self.done or self.closed:
            return None
        try:
            message = self.session.messages.get_nowait()
        except Empty:
            if not self.session.process.is_alive():
                message = ("error", "Recognition worker stopped unexpectedly")
            else:
                return None
        if message[0] in ("result", "batch_result", "error"):
            self.done = True
            self.session.active = False
        return message

    def stop(self):
        if not self.closed:
            self.session.close()
            self.closed = True

    def close(self):
        if self.closed:
            return
        if self.started and not self.done:
            self.session.close()
        self.closed = True


class RecognitionJob:
    def __init__(
        self, source: str, *, lang: str = "en", areas=None, sources=None, mask="*",
        save_areas=False, candidate_threshold=None,
    ) -> None:
        context = multiprocessing.get_context("spawn")
        self.messages = context.Queue()
        self._closed = False
        self.process = context.Process(
            target=recognize_worker,
            args=(source, self.messages, lang),
            kwargs={"areas": areas, "sources": sources, "mask": mask, "save_areas": save_areas,
                    "candidate_threshold": candidate_threshold},
            daemon=True,
        )

    def start(self) -> None:
        self.process.start()

    def poll(self) -> tuple[str, str] | None:
        try:
            return self.messages.get_nowait()
        except Empty:
            if self.process.exitcode is not None:
                return (
                    "error",
                    f"Recognition stopped unexpectedly (exit {self.process.exitcode}).",
                )
            return None

    def stop(self) -> None:
        """Terminate native OCR immediately instead of waiting for a page to finish."""
        if not self._closed and self.process.pid is not None and self.process.is_alive():
            self.process.terminate()
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        if self.process.pid is not None:
            self.process.join(timeout=0.2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=1)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=1)
            self.process.close()
        self.messages.close()
        self._closed = True
