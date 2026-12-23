# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
import asyncio
import os
import sys
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))

from summarize import SummarizeProcessor  # noqa: E402
from streaming import StreamContext  # noqa: E402


def _runnable(text: str = "summary") -> mock.AsyncMock:
    runnable = mock.AsyncMock()
    runnable.ainvoke.return_value = mock.Mock(content=text)
    return runnable


def _context() -> mock.Mock:
    context = mock.Mock()
    context.progress_calls = []
    context.set_progress = lambda p: context.progress_calls.append(p)
    return context


def test_single_split_reports_start_progress():
    runnable = _runnable()
    processor = SummarizeProcessor(runnable)
    context = _context()
    with mock.patch(
        'summarize.run_runnable_with_streaming',
        new=mock.AsyncMock(return_value="final"),
    ):
        asyncio.run(processor({'input': 'short text.'}, context=context))
    assert 10 in context.progress_calls


def test_multi_split_reports_increasing_progress_to_100():
    runnable = _runnable()
    # chunk_size = n_ctx/4 must exceed the splitter's 600-char overlap
    processor = SummarizeProcessor(runnable, n_ctx=3200)
    context = _context()
    long_input = "Sentence one here. " * 60
    with mock.patch(
        'summarize.run_runnable_with_streaming',
        new=mock.AsyncMock(return_value="final"),
    ):
        asyncio.run(processor({'input': long_input}, context=context))
    assert len(context.progress_calls) > 1
    assert context.progress_calls == sorted(context.progress_calls)
    assert context.progress_calls[-1] == 100


def test_no_context_still_works():
    runnable = _runnable()
    processor = SummarizeProcessor(runnable)
    with mock.patch(
        'summarize.run_runnable_with_streaming',
        new=mock.AsyncMock(return_value="final"),
    ):
        result = asyncio.run(processor({'input': 'short text.'}, context=None))
    assert result == {'output': 'final'}


def test_flush_progress_awaits_detached_sends():
    sent = []

    async def slow_progress(progress: float) -> bool:
        await asyncio.sleep(0.01)
        sent.append(progress)
        return True

    context = StreamContext(progress_callback=slow_progress)

    async def run() -> None:
        context.set_progress(50)
        context.set_progress(100)
        # Terminal submission point: nothing may still be in flight here
        await context.flush_progress()

    asyncio.run(run())
    assert sorted(sent) == [50, 100]
    assert not context._pending_progress


def test_flush_progress_noop_without_pending():
    context = StreamContext()
    asyncio.run(context.flush_progress())
    asyncio.run(StreamContext(progress_callback=lambda p: True).flush_progress())
