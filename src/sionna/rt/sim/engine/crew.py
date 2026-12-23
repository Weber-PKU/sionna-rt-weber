"""Who does the work of a run that needs a graphics card: this process itself, or one more process for every card.

A run (moving.py, still.py) is a list of steps that must take effect one after the other. What a step needs from a card are
tasks, calls of run.work(name, ...), whose results depend on nothing but the job and the chains known so far. So tasks can be done
anywhere and in any order, while this process alone keeps the state of the run, takes the results in the order of the steps, and
writes. The result is therefore the same on any number of cards, and a checkpoint knows nothing of them.

    run.proceed(step)       a generator: it yields the tasks of the step as a list, is given their results, and then takes
                            effect. It may ask again. Before the first yield it only asks.
    run.independent(step)   the tasks need no chains, so they can be done before the steps ahead of it are finished: launches
    run.changes_chains(step)       steps after it need what it finds
    run.news(mark)          the chains found since `mark`, for run.learn() in another process, and the next mark

Schedule does the steps with a crew: Alone works here, Crew has a process per card, which keeps a copy of the chains. With a Crew this
process touches no card and loads no scene: what it must know of the scene the first card tells it (Stage.on_paper).
"""
from __future__ import annotations

import os
import pickle
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field

from ..data.jobspec import Job
from ..processes import command, tied
from . import memory
from .stopwatch import Stopwatch

QUEUED = 2                              # tasks at a card: one at work, one waiting, so that it never idles
AHEAD = 8                               # tasks per card that may be done before their turn; their results wait in memory


class CardLost(RuntimeError):
    """The process of a card ended before its work was done."""


@dataclass
class Answer:
    result: object
    seconds: float = 0.0
    by_name: dict = field(default_factory=dict)          # where these seconds went, and what is to be told, in the process of a card
    warnings: list = field(default_factory=list)


# ------------------------------------------------------------------------------------------------ the order of things
@dataclass
class _Asked:
    """A step that was begun: its generator, the tasks that no card has yet, and what was asked for."""
    generator: object
    tasks: list
    answers: list[Future] = field(default_factory=list)


class Schedule:
    """Does the steps of a run in their order, with their tasks as early as they can be."""

    def __init__(self, run, crew):
        self.run, self.crew, self._asked = run, crew, {}

    def do(self, k: int) -> float:
        """Step k takes effect. Returns what it cost: the seconds of its tasks, shared among the cards, and those spent here."""
        self._ask(k)
        while k not in self._asked:                                  # the cards are busy with what comes later
            self.crew.wait()
            self._ask(k)
        step, seconds, spent = self._asked[k], 0.0, 0.0
        while True:
            while step.tasks or not all(a.done() for a in step.answers):
                self.crew.wait()
                self._ask(k)
            answers, step.answers = [a.result() for a in step.answers], []
            seconds += sum(a.seconds for a in answers)
            for answer in answers:                                   # here, and not where they come in: others read these on this thread
                for name, s in answer.by_name.items():
                    self.run.watch.seconds[name] += s
                for text in answer.warnings:
                    self.run.warn(text)
            start = time.time()
            try:
                step.tasks = list(step.generator.send([a.result for a in answers]))
            except StopIteration:
                del self._asked[k]
                return seconds / self.crew.cards + spent + time.time() - start
            spent += time.time() - start
            self._ask(k)

    def _ask(self, k: int) -> None:
        """Hands out tasks, first those of step k, then those of later steps that can be done already."""
        known = True                                                 # nothing before it can still change the chains
        for j in range(k, len(self.run.steps)):
            if not self.crew.has_room() or j > k and self._waiting() >= self.crew.ahead:
                return
            independent = self.run.independent(self.run.steps[j])
            if independent or known:
                if j not in self._asked:
                    generator = self.run.proceed(self.run.steps[j])
                    self._asked[j] = _Asked(generator, list(next(generator)))
                step = self._asked[j]
                while step.tasks and self.crew.has_room():
                    step.answers.append(self.crew.send(self.run, step.tasks.pop(0)))
            known = known and not self.run.changes_chains(self.run.steps[j])

    def _waiting(self) -> int:
        return sum(len(s.answers) + len(s.tasks) for s in self._asked.values())


def carry_out(run, step) -> None:
    """One step from its beginning to its end, here."""
    generator = run.proceed(step)
    tasks = next(generator)
    try:
        while True:
            tasks = generator.send([run.work(*task) for task in tasks])
    except StopIteration:
        pass


# ------------------------------------------------------------------------------------------------ this process
class Alone:
    """This process does everything, on the card it has."""
    cards, ahead = 1, 0

    def send(self, run, task: tuple) -> Future:
        answer, start = Future(), time.time()
        answer.set_result(Answer(run.work(*task), time.time() - start))
        return answer

    def has_room(self) -> bool:
        return True

    def about(self) -> None:
        """The scene is loaded here."""

    def pids(self) -> list[int]:
        return [os.getpid()]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


# ------------------------------------------------------------------------------------------------ one process per card
class Crew:
    """A process for each of these cards (numbers of nvidia-smi). It ends with the first card that fails, and its error says which."""

    def __init__(self, job: Job, numbers: list[int]):
        self.cards, self.ahead = len(numbers), AHEAD * len(numbers)
        self._news = threading.Condition()
        self._hands = [_Hand(job, n, self._news) for n in numbers]

    def about(self) -> dict:
        """What the first card says of the scene, once it is loaded there (Stage.about)."""
        answer = self._hands[0].put(None, ("about",))
        while not answer.done():
            self.wait()
        return answer.result().result

    def send(self, run, task: tuple) -> Future:
        return min(self._hands, key=lambda h: len(h.open)).send(run, task)

    def has_room(self) -> bool:
        return any(len(h.open) < QUEUED for h in self._hands)

    def wait(self) -> None:
        """Until a card has finished a task. Raises what went wrong at any of them."""
        with self._news:
            self._news.wait_for(lambda: any(h.finished or h.error for h in self._hands))
            for h in self._hands:
                h.finished = 0
        for h in self._hands:
            if h.error:
                raise h.error

    def pids(self) -> list[int]:
        return [os.getpid(), *(h.process.pid for h in self._hands)]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for h in self._hands:
            h.end()


class _Hand:
    """The process of one card, as seen from the run. Two threads carry the messages, so that neither side waits for the other to read."""

    def __init__(self, job: Job, number: int, news: threading.Condition):
        env = tied({**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(number)})
        self.number, self.open, self.finished, self.error, self._news = number, {}, 0, None, news
        self._mark, self._count, self._out = None, 0, queue.SimpleQueue()
        self.process = subprocess.Popen(command("card"), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._out.put(pickle.dumps((job.fields, job._root)))
        for work in (self._write, self._read):
            threading.Thread(target=work, daemon=True).start()

    def send(self, run, task: tuple) -> Future:
        news, self._mark = run.news(self._mark)
        return self.put(news, task)

    def put(self, news, task: tuple) -> Future:
        self._count += 1
        answer = self.open[self._count] = Future()
        self._out.put(pickle.dumps((self._count, news, task), pickle.HIGHEST_PROTOCOL))
        return answer

    def _write(self) -> None:
        try:
            while (message := self._out.get()) is not None:
                self.process.stdin.write(message)
                self.process.stdin.flush()
        except OSError:                                              # it has ended; _read() says so
            pass

    def _read(self) -> None:
        try:
            while True:
                number, result, seconds, by_name, warnings, error = pickle.load(self.process.stdout)
                if error:
                    return self._failed(error[1] if error[0] == "CardFull" else f"card {self.number}: {error[0]}: {error[1]}", memory.CardFull if error[0] == "CardFull" else CardLost)
                with self._news:
                    self.open.pop(number).set_result(Answer(result, seconds, by_name, warnings))
                    self.finished += 1
                    self._news.notify_all()
        except (EOFError, OSError, pickle.UnpicklingError):
            code = self.process.wait()
            why = "it was killed; the computer may have run out of memory" if code == -9 else f"exit code {code}"
            self._failed(f"the process that worked on card {self.number} ended in the middle of its work ({why}). What it said last is in the output of the run")

    def _failed(self, text: str, kind=CardLost) -> None:
        with self._news:
            self.error = kind(text)
            self._news.notify_all()

    def end(self) -> None:
        self._out.put(None)
        self.process.kill()
        self.process.wait()


def serve_card() -> None:
    """The process of one card: takes the job from stdin, then one task after the other, and answers on stdout."""
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                                    # whatever else prints goes to stderr
    from .run import prepare                                         # it imports this module
    take, warnings, stop = lambda: pickle.load(sys.stdin.buffer), [], False
    fields, root = take()
    try:                                                             # at once, while the others load the scene as well
        run, broken = prepare(Job(fields, root), None, Stopwatch(), warnings.append), None
    except Exception as error:  # noqa: BLE001 (told with the first task)
        run, broken = None, error
    while not stop:
        try:
            number, news, task = take()
        except EOFError:
            return
        start = time.time()
        try:
            if broken:
                raise broken
            run.watch.seconds.clear()
            if news is not None:
                run.learn(news)
            answer = (number, run.stage.about(run.job) if task == ("about",) else run.work(*task), time.time() - start, dict(run.watch.seconds), list(warnings), None)
        except Exception as error:  # noqa: BLE001 (it is told where the run is, which ends with it)
            import traceback
            traceback.print_exc()
            told = memory.shortage(f"A step on this card ({task[0]})") if memory.is_short(error) and not isinstance(error, memory.CardFull) else error
            answer, stop = (number, None, 0.0, {}, [], (type(told).__name__, str(told))), True
        pickle.dump(answer, answers, pickle.HIGHEST_PROTOCOL)
        answers.flush()
        warnings.clear()
