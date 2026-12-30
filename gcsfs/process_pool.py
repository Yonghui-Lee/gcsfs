"""Process pool for large ranged reads (``GCSFileSystem(read_processes=N)``).

All requests of one ``GCSFileSystem`` run on a single asyncio event-loop
thread, and that thread holds the GIL while it parses HTTP responses. One
Python process therefore tops out at roughly one CPU core of read work,
however many threads call into it, and extra event loops in the same process
only compete for the GIL.

With ``read_processes=N``, ``cat_ranges`` splits the requested byte ranges
into parts and fetches them in ``N`` spawned worker processes. Each worker has
its own filesystem instance, event loop and GIL, streams the responses straight
into a shared temporary file, and the caller gets zero-copy, read-only
``memoryview`` slices of that file. The file lives in ``/dev/shm`` when
available, so the data stays in memory.

Like ``cat_file(..., concurrency=N)``, one range is read with several requests
and no pinned generation, so an object overwritten during the read can return
mixed content.
"""

from __future__ import annotations

import asyncio
import collections
import errno
import mmap
import multiprocessing
import os
import shutil
import statistics
import tempfile
import weakref
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import fsspec.asyn

from .retry import retry_request, validate_response

# Largest byte range one worker task fetches.
PART_SIZE = 32 * 2**20
# Concurrent range requests a worker uses for one part, and the smallest
# range worth giving its own request.
WORKER_STREAMS = 4
MIN_STREAM_SIZE = 4 * 2**20
# A part still running after HEDGE_FACTOR times the recent median part time,
# and at least HEDGE_MIN_S seconds, gets a backup request on another worker.
HEDGE_FACTOR = 6
HEDGE_MIN_S = 2.0
# Number of completed parts needed before the median is trusted.
HEDGE_WARMUP_PARTS = 8

_worker_fs = None


def _worker_init(cls, storage_args, storage_options):
    global _worker_fs
    _worker_fs = cls(*storage_args, **storage_options)


def _worker_ready():
    return os.getpid()


def _worker_fs_spec(fs):
    """How a worker rebuilds ``fs``: a synchronous instance without a pool."""
    options = dict(fs.storage_options)
    options.update(asynchronous=False, read_processes=0)
    options.pop("loop", None)  # event loops can't be sent to other processes
    return type(fs), fs.storage_args, options


def _pwrite_all(fd, data, offset):
    view = memoryview(data)
    while view:
        n = os.pwrite(fd, view, offset)
        if n <= 0:
            raise OSError(f"pwrite wrote {n} bytes")
        view, offset = view[n:], offset + n


@retry_request(retries=6)
async def _fetch_into(fs, path, start, end, fd, offset, past_eof_ok):
    """Streams bytes ``[start, end)`` of ``path`` into ``fd`` at ``offset``.

    Returns the number of bytes written, which is less than ``end - start``
    when the object ends inside the range. A range that starts at or past the
    end of the object writes nothing if ``past_eof_ok``, and otherwise raises
    the same error as ``cat_file``.
    """
    await fs._set_session()
    async with fs.session.get(
        url=fs.url(path),
        params=fs._get_params({}),
        headers=fs._get_headers({"Range": f"bytes={start}-{end - 1}"}),
        timeout=fs.requests_timeout,
    ) as r:
        if r.status == 416 and past_eof_ok:
            return 0
        if r.status >= 400:
            validate_response(r.status, await r.read(), path)
        if r.status != 206 and start > 0:
            raise OSError(f"Range request for {path} returned status {r.status}")
        pos = 0
        async for chunk in r.content.iter_any():
            if pos + len(chunk) > end - start:
                raise OSError(f"Got more than {end - start} bytes from {path}")
            _pwrite_all(fd, chunk, offset + pos)
            pos += len(chunk)
    return pos


async def _fetch_streams(fs, buffer_path, offset, path, streams, first_part):
    """Runs every stream to completion before closing the buffer file.

    Returning early on the first error would leave sibling streams writing
    through a closed descriptor number that the next task may reuse.
    """
    start = streams[0][0]
    fd = os.open(buffer_path, os.O_WRONLY)
    try:
        results = await asyncio.gather(
            *(
                _fetch_into(
                    fs,
                    path,
                    s,
                    e,
                    fd,
                    offset + s - start,
                    past_eof_ok=not (first_part and s == start),
                )
                for s, e in streams
            ),
            return_exceptions=True,
        )
    finally:
        os.close(fd)
    for res in results:
        if isinstance(res, BaseException):
            raise res
    return results


def _worker_fetch(buffer_path, offset, path, start, end, first_part):
    """Worker task: writes bytes ``[start, end)`` of ``path`` into the buffer.

    The range is split into up to ``WORKER_STREAMS`` concurrent requests on the
    worker's own event loop. Returns the number of bytes written from
    ``start`` on, which is short when the object ends inside the range.
    """
    fs = _worker_fs
    step = max(-(-(end - start) // WORKER_STREAMS), MIN_STREAM_SIZE)
    streams = [(s, min(s + step, end)) for s in range(start, end, step)]
    written = fsspec.asyn.sync(
        fs.loop, _fetch_streams, fs, buffer_path, offset, path, streams, first_part
    )
    return _contiguous(written, [e - s for s, e in streams])


def _contiguous(written, sizes):
    """Bytes available from the start, given per-piece written/requested sizes.

    Pieces after the first short one lie past the end of the object.
    """
    total = 0
    for got, want in zip(written, sizes):
        total += got
        if got < want:
            break
    return total


def _buffer_dir():
    """Directory for temporary read buffers, in memory when possible."""
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        return "/dev/shm"
    return None  # the platform temporary directory


def _reserve(fd, size, directory):
    """Sizes the buffer file, failing fast if ``directory`` lacks the space.

    Checking free space is much cheaper than allocating (and zeroing) every
    page here on the event-loop thread. Workers still raise if the space runs
    out while they write.
    """
    st = os.fstatvfs(fd)
    if st.f_bavail * st.f_frsize < size:
        raise OSError(
            errno.ENOSPC, f"Not enough space for a {size}-byte read buffer", directory
        )
    os.ftruncate(fd, size)


def _cleanup(pool, tmpdir, pid, wait=False):
    """Stops ``pool`` and removes ``tmpdir``, only in the process that made them."""
    if os.getpid() != pid:
        return  # a forked child must not stop or delete its parent's pool
    pool.shutdown(wait=wait, cancel_futures=True)
    shutil.rmtree(tmpdir, ignore_errors=True)


class ProcessPoolFetcher:
    """Fetches byte ranges for one filesystem in a pool of worker processes.

    The pool is started on first use with the "spawn" start method, so it is
    safe in processes that use CUDA or threads. A forked child gets a new pool
    of its own, and a pool that loses a worker is replaced on the next call.
    """

    def __init__(self, fs, processes):
        self._fs = fs
        self.processes = processes
        self._pool = None
        self._pid = None
        self._tmpdir = None
        self._finalizer = None
        self._slots = None
        # Recent run times of parts, to spot stalled requests.
        self._recent = collections.deque(maxlen=256)

    def _get_pool(self):
        if self._pool is None or self._pid != os.getpid():
            pool = ProcessPoolExecutor(
                self.processes,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
                initargs=_worker_fs_spec(self._fs),
            )
            tmpdir = tempfile.mkdtemp(prefix="gcsfs-read-", dir=_buffer_dir())
            self._finalizer = weakref.finalize(
                self, _cleanup, pool, tmpdir, os.getpid()
            )
            self._pool, self._pid, self._tmpdir = pool, os.getpid(), tmpdir
        return self._pool

    def start(self):
        """Starts all workers now, for example before a timed region."""
        pool = self._get_pool()
        for f in [pool.submit(_worker_ready) for _ in range(self.processes)]:
            f.result()

    def close(self):
        """Stops the workers. The next read starts a new pool."""
        if self._finalizer is not None:
            self._finalizer.detach()
            if self._pid == os.getpid():
                _cleanup(self._pool, self._tmpdir, self._pid, wait=True)
        self._pool = self._tmpdir = self._finalizer = None

    def _submit(self, *args):
        return self._get_pool().submit(_worker_fetch, *args)

    def _hedge_after(self):
        """Seconds before a running part gets a backup request."""
        if len(self._recent) < HEDGE_WARMUP_PARTS:
            return HEDGE_MIN_S * HEDGE_FACTOR
        return max(HEDGE_MIN_S, HEDGE_FACTOR * statistics.median(self._recent))

    async def _fetch_part(self, args):
        """Fetches one part, sending a backup request if it stalls.

        Now and then one request stalls for tens of seconds while the others
        are fast, and one slow part delays the whole call. Both requests write
        the same bytes to the same place, so the first success wins and the
        other is cancelled if it hasn't started, or ignored.
        """
        if self._slots is None:
            self._slots = asyncio.Semaphore(2 * self.processes)
        # Keep at most two parts per worker submitted, so the timer below
        # measures run time plus at most one queued part, not the whole call.
        async with self._slots:
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            first = asyncio.wrap_future(self._submit(*args))
            done, _ = await asyncio.wait({first}, timeout=self._hedge_after())
            if done:
                self._recent.append(loop.time() - t0)
                return first.result()
            pending = {first, asyncio.wrap_future(self._submit(*args))}
            error = None
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for fut in done:
                    if fut.exception() is None:
                        for other in pending:
                            other.cancel()
                        return fut.result()
                    error = fut.exception()
            raise error

    async def cat_ranges(self, paths, starts, ends, on_error="return"):
        """Returns the bytes of each range as a read-only ``memoryview``.

        Ranges must have non-negative integer starts and ends. A range that
        runs past the end of its object is truncated, and an empty range
        (``start >= end``) returns no bytes, as in ``cat_file``. With
        ``on_error="return"``, a range that fails is returned as its exception,
        otherwise the first error is raised.
        """
        try:
            return await self._cat_ranges(paths, starts, ends, on_error)
        except BrokenProcessPool:
            # A worker died (for example killed for memory). Start a new pool
            # and try once more.
            self.close()
            return await self._cat_ranges(paths, starts, ends, on_error)

    async def _cat_ranges(self, paths, starts, ends, on_error):
        total = sum(max(0, e - s) for s, e in zip(starts, ends))
        if total == 0:
            return [memoryview(b"") for _ in paths]
        self._get_pool()
        fd, buffer_path = tempfile.mkstemp(dir=self._tmpdir)  # mode 0o600
        try:
            _reserve(fd, total, self._tmpdir)
            parts, owner, offsets, off = [], [], [], 0
            for i, (path, start, end) in enumerate(zip(paths, starts, ends)):
                offsets.append(off)
                path = self._fs._strip_protocol(path)
                for ps in range(start, end, PART_SIZE):
                    pe = min(ps + PART_SIZE, end)
                    parts.append(
                        (buffer_path, off + ps - start, path, ps, pe, ps == start)
                    )
                    owner.append(i)
                off += max(0, end - start)
            results = await asyncio.gather(
                *(self._fetch_part(args) for args in parts), return_exceptions=True
            )
            errors, written = {}, collections.defaultdict(list)
            for i, args, res in zip(owner, parts, results):
                if isinstance(res, BrokenProcessPool) or not isinstance(
                    res, (int, Exception)
                ):
                    raise res  # pool failure or cancellation, not a per-range error
                if isinstance(res, Exception):
                    errors.setdefault(i, res)
                else:
                    written[i].append((res, args[4] - args[3]))
            if errors and on_error == "raise":
                raise next(iter(errors.values()))
            mm = mmap.mmap(fd, total, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
            os.unlink(buffer_path)
        # The mapping outlives the file name and is freed with its last view.
        view = memoryview(mm)
        out = []
        for i, o in enumerate(offsets):
            if i in errors:
                out.append(errors[i])
            else:
                got, want = zip(*written[i]) if written[i] else ((), ())
                out.append(view[o : o + _contiguous(got, want)])
        return out
