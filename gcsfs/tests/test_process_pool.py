"""Tests for GCSFileSystem(read_processes=N), the multi-process cat_ranges path."""

import asyncio
import errno
import os
import random
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace
from unittest import mock

import fsspec.asyn
import pytest

from gcsfs import process_pool
from gcsfs.tests.settings import TEST_BUCKET

BIG = random.Random(0).randbytes(10 * 2**20 + 123)
SMALL = b"hello world"


@pytest.fixture
def objects(gcs):
    big, small = f"{TEST_BUCKET}/pp/big", f"{TEST_BUCKET}/pp/small"
    gcs.pipe(big, BIG)
    gcs.pipe(small, SMALL)
    return big, small


@pytest.fixture
def pooled(gcs_factory):
    fs = gcs_factory(read_processes=2)
    try:
        yield fs
    finally:
        if fs._process_fetcher is not None:
            fs._process_fetcher.close()


def test_matches_plain_cat_ranges(gcs, pooled, objects, monkeypatch):
    # Small parts, so each large range spans several worker tasks.
    monkeypatch.setattr(process_pool, "PART_SIZE", 3 * 2**20)
    big, small = objects
    paths = [big, big, big, small, big, small]
    starts = [0, 5, 2**20, 0, len(BIG) - 10, 3]
    ends = [len(BIG), 4096, 9 * 2**20 + 7, len(SMALL), len(BIG), 3]

    got = pooled.cat_ranges(paths, starts, ends, on_error="raise")

    assert [bytes(g) for g in got] == gcs.cat_ranges(
        paths, starts, ends, on_error="raise"
    )


def test_range_past_end_is_truncated(gcs, pooled, objects, monkeypatch):
    monkeypatch.setattr(process_pool, "PART_SIZE", 3 * 2**20)
    big, small = objects
    paths = [big, small, big]
    starts = [len(BIG) - 100, 2, 8 * 2**20]
    ends = [len(BIG) + 5 * 2**20, 1000, 20 * 2**20]

    got = pooled.cat_ranges(paths, starts, ends, on_error="raise")

    assert [bytes(g) for g in got] == gcs.cat_ranges(
        paths, starts, ends, on_error="raise"
    )
    assert bytes(got[0]) == BIG[-100:]


def test_range_starting_past_end_fails_like_plain(gcs, pooled, objects):
    _, small = objects
    args = ([small, small], [len(SMALL) + 10, 0], [len(SMALL) + 20, 5])

    got = pooled.cat_ranges(*args, on_error="return")
    want = gcs.cat_ranges(*args, on_error="return")

    assert type(got[0]) is type(want[0])
    assert isinstance(got[0], Exception)
    assert bytes(got[1]) == want[1] == SMALL[:5]


def test_missing_object(pooled, objects):
    _, small = objects
    missing = f"{TEST_BUCKET}/pp/missing"

    got = pooled.cat_ranges([missing, small], [0, 0], [10, 5], on_error="return")

    assert isinstance(got[0], FileNotFoundError)
    assert bytes(got[1]) == SMALL[:5]
    with pytest.raises(FileNotFoundError):
        pooled.cat_ranges([missing], [0], [10], on_error="raise")


def test_empty_and_reversed_ranges(pooled, objects):
    _, small = objects
    assert pooled.cat_ranges([small, small], [3, 5], [3, 2]) == [b"", b""]
    got = pooled.cat_ranges([small, small], [3, 0], [3, 4])
    assert [bytes(g) for g in got] == [b"", SMALL[:4]]


@pytest.mark.parametrize(
    "starts, ends",
    [([-5], [None]), ([None], [4]), ([0], [-2])],
)
def test_open_ended_ranges_use_default_path(pooled, objects, starts, ends):
    _, small = objects

    got = pooled.cat_ranges([small], starts, ends, on_error="raise")

    assert isinstance(got[0], bytes)
    assert pooled._process_fetcher is None


def test_per_read_kwargs_use_default_path(pooled, objects):
    _, small = objects

    got = pooled.cat_ranges([small], [0], [4], generation=None)

    assert got == [SMALL[:4]]
    assert pooled._process_fetcher is None


@pytest.mark.parametrize("value", [-1, True, 1.5, "2"])
def test_read_processes_must_be_non_negative_int(gcs_factory, value):
    with pytest.raises(ValueError, match="read_processes"):
        gcs_factory(read_processes=value)


def test_worker_fs_spec_is_sync_without_pool(gcs_factory):
    fs = gcs_factory(read_processes=3)

    cls, args, options = process_pool._worker_fs_spec(fs)

    assert cls is type(fs)
    assert options["read_processes"] == 0
    assert options["asynchronous"] is False
    assert "loop" not in options


@pytest.mark.asyncio
async def test_async_filesystem(gcs, objects):
    big, small = objects
    options = {**gcs.storage_options, "read_processes": 2}
    fs = type(gcs)(asynchronous=True, skip_instance_cache=True, **options)
    try:
        got = await fs._cat_ranges([big, small], [5, 0], [5000, 5], on_error="raise")
        assert [bytes(g) for g in got] == [BIG[5:5000], SMALL[:5]]
    finally:
        if fs._process_fetcher is not None:
            fs._process_fetcher.close()
        if fs._session is not None:
            await fs._session.close()


def test_default_parts_split_into_streams(gcs, pooled, objects):
    # One 10 MiB part is read as three concurrent streams inside a worker, and
    # the last stream of the second range starts past the end of the object.
    big, _ = objects
    paths, starts, ends = [big, big], [0, 100], [len(BIG), len(BIG) + 5 * 2**20]

    got = pooled.cat_ranges(paths, starts, ends, on_error="raise")

    assert [bytes(g) for g in got] == [BIG, BIG[100:]]


def test_streams_finish_before_buffer_is_closed(tmp_path, monkeypatch):
    finished = []

    async def fake_fetch_into(fs, path, start, end, fd, offset, past_eof_ok):
        if start == 0:
            raise OSError("first stream failed")
        await asyncio.sleep(0.2)
        os.pwrite(fd, b"x", offset)
        finished.append(start)
        return end - start

    monkeypatch.setattr(process_pool, "_fetch_into", fake_fetch_into)
    monkeypatch.setattr(
        process_pool, "_worker_fs", SimpleNamespace(loop=fsspec.asyn.get_loop())
    )
    buffer = tmp_path / "buffer"
    buffer.write_bytes(bytes(16 * 2**20))

    with pytest.raises(OSError, match="first stream failed"):
        process_pool._worker_fetch(str(buffer), 0, "b/o", 0, 16 * 2**20, True)

    assert len(finished) == 3  # the other streams ran to completion first


def test_pwrite_all_retries_short_writes(tmp_path, monkeypatch):
    real_pwrite = os.pwrite
    monkeypatch.setattr(
        process_pool.os, "pwrite", lambda fd, data, off: real_pwrite(fd, data[:3], off)
    )
    path = tmp_path / "f"
    path.write_bytes(bytes(10))
    fd = os.open(path, os.O_WRONLY)
    try:
        process_pool._pwrite_all(fd, b"abcdefgh", 1)
    finally:
        os.close(fd)
    assert path.read_bytes() == b"\0abcdefgh\0"


def test_cleanup_skips_pools_of_other_processes(tmp_path):
    pool = mock.Mock()
    process_pool._cleanup(pool, str(tmp_path), pid=os.getpid() + 1)
    pool.shutdown.assert_not_called()
    assert tmp_path.exists()

    process_pool._cleanup(pool, str(tmp_path), pid=os.getpid())
    pool.shutdown.assert_called_once()
    assert not tmp_path.exists()


class _ScriptedFetcher(process_pool.ProcessPoolFetcher):
    """Runs each submitted part with the next scripted function in a thread."""

    def __init__(self, *script, processes=1):
        fs = SimpleNamespace(
            _strip_protocol=lambda path: path, storage_args=(), storage_options={}
        )
        super().__init__(fs=fs, processes=processes)
        self.script = list(script)
        self.calls = 0
        self.executor = ThreadPoolExecutor(4)

    def _submit(self, *args):
        fn = self.script[self.calls]
        self.calls += 1
        if isinstance(fn, Future):
            return fn  # a part still waiting in the queue
        return self.executor.submit(fn)


def _after(seconds, result=None, error=None):
    def run():
        time.sleep(seconds)
        if error is not None:
            raise error
        return result

    return run


@pytest.fixture
def fast_hedging(monkeypatch):
    monkeypatch.setattr(process_pool, "HEDGE_MIN_S", 0.05)
    monkeypatch.setattr(process_pool, "HEDGE_FACTOR", 1)
    monkeypatch.setattr(process_pool, "HEDGE_WARMUP_PARTS", 1)


@pytest.mark.asyncio
async def test_fast_part_gets_no_backup(fast_hedging):
    fetcher = _ScriptedFetcher(_after(0, 7))
    assert await fetcher._fetch_part(()) == 7
    assert fetcher.calls == 1


@pytest.mark.asyncio
async def test_stalled_part_gets_backup(fast_hedging):
    fetcher = _ScriptedFetcher(_after(2, 1), _after(0, 2))
    t0 = time.monotonic()
    assert await fetcher._fetch_part(()) == 2
    assert fetcher.calls == 2
    assert time.monotonic() - t0 < 1


@pytest.mark.asyncio
async def test_failed_stalled_part_uses_backup(fast_hedging):
    fetcher = _ScriptedFetcher(_after(0.2, error=OSError("slow")), _after(0.5, 3))
    assert await fetcher._fetch_part(()) == 3


@pytest.mark.asyncio
async def test_part_fails_when_both_requests_fail(fast_hedging):
    fetcher = _ScriptedFetcher(
        _after(0.2, error=OSError("first")), _after(0, error=OSError("backup"))
    )
    with pytest.raises(OSError):
        await fetcher._fetch_part(())


@pytest.mark.asyncio
async def test_quick_failure_is_not_retried(fast_hedging):
    fetcher = _ScriptedFetcher(_after(0, error=FileNotFoundError("x")))
    with pytest.raises(FileNotFoundError):
        await fetcher._fetch_part(())
    assert fetcher.calls == 1


@pytest.mark.asyncio
async def test_broken_pool_is_replaced(fast_hedging):
    def broken():
        raise BrokenProcessPool("a worker died")

    fetcher = _ScriptedFetcher(broken, _after(0, 4))
    try:
        first_pool = fetcher._get_pool()
        got = await fetcher.cat_ranges(["b/o"], [0], [4])
        assert bytes(got[0]) == bytes(4)  # the scripted worker writes nothing
        assert fetcher.calls == 2
        assert fetcher._pool is not first_pool
    finally:
        fetcher.close()


@pytest.mark.asyncio
async def test_losing_backup_is_cancelled(fast_hedging):
    queued_backup = Future()
    fetcher = _ScriptedFetcher(_after(0.3, 1), queued_backup)

    assert await fetcher._fetch_part(()) == 1

    await asyncio.sleep(0.01)  # let the cancellation reach the pool's future
    assert fetcher.calls == 2
    assert queued_backup.cancelled()


def test_reserve_fails_fast_without_space(tmp_path, monkeypatch):
    monkeypatch.setattr(
        process_pool.os,
        "fstatvfs",
        lambda fd: SimpleNamespace(f_bavail=1, f_frsize=4096),
    )
    fd = os.open(tmp_path / "buffer", os.O_RDWR | os.O_CREAT)
    try:
        with pytest.raises(OSError) as err:
            process_pool._reserve(fd, 2**20, str(tmp_path))
    finally:
        os.close(fd)
    assert err.value.errno == errno.ENOSPC


def test_contiguous_stops_at_first_short_piece():
    assert process_pool._contiguous([4, 4, 2], [4, 4, 4]) == 10
    assert process_pool._contiguous([4, 1, 0], [4, 4, 4]) == 5
    assert process_pool._contiguous([], []) == 0
