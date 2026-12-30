Multi-process reads
===================

All requests of one ``GCSFileSystem`` run on a single asyncio event-loop
thread, and that thread holds the GIL while it parses HTTP responses. One
Python process therefore reads at most about one CPU core's worth of data,
roughly 0.5 to 1 GB/s on standard buckets, no matter how many threads call
into it. Adding event loops in the same process doesn't help, because they
compete for the GIL.

The experimental ``read_processes`` option moves ranged reads into worker
processes, each with its own event loop and GIL:

.. code-block:: python

    fs = gcsfs.GCSFileSystem(read_processes=8)
    chunks = fs.cat_ranges(paths, starts, ends)  # list of memoryview

With ``read_processes=N``, ``cat_ranges`` splits the requested ranges into
parts of up to 32 MiB and fetches them in ``N`` spawned worker processes.
Each worker streams its responses straight into a temporary file in
``/dev/shm`` (the system temporary directory when ``/dev/shm`` is missing),
and the caller gets zero-copy, read-only ``memoryview`` slices of that file.
A part that stalls gets a backup request on another worker.

Only ``cat_ranges`` uses the workers. ``open()``, ``cat_file()`` and
``get()`` are unchanged, and Zonal and Rapid Cache Ultra buckets keep using
their gRPC read path, which doesn't hold the GIL.

PyTorch distributed checkpoints
-------------------------------

PyTorch's ``FsspecReader`` (in releases that include pytorch/pytorch#194881)
reads each batch of a checkpoint with ``cat_ranges`` and passes extra keyword
arguments to the filesystem, so the option needs no PyTorch change:

.. code-block:: python

    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.fsspec_filesystem import FsspecReader

    reader = FsspecReader("gs://bucket/checkpoint", read_processes=8)
    dcp.load(state_dict, storage_reader=reader)

On a c4-standard-96 VM with Tier_1 networking, loading a 64 GB checkpoint
from a standard bucket with 8 ranks went from 2.6 GB/s to 7.2-8.1 GB/s with
``read_processes=8`` per rank.

Notes
-----

- Each process that reads starts its own pool on first use, with the
  "spawn" start method, so the option is safe with CUDA. Eight ranks with
  ``read_processes=8`` run 64 worker processes on the node. Spawned workers
  import the main module, so scripts need an ``if __name__ == "__main__":``
  guard.
- Workers receive the filesystem's storage options, including any ``token``,
  through the multiprocessing pipe. Nothing is written to disk.
- Data in flight lives in ``/dev/shm``. The whole buffer of one call stays
  allocated until every view returned by that call is released. Containers
  often limit ``/dev/shm`` to 64 MB, so mount a larger memory-backed volume
  there, for example ``emptyDir: {medium: Memory}`` on GKE. A call that
  doesn't fit fails before it starts downloading.
- Ranges must have non-negative integer starts and ends. Other calls, and
  calls with ``max_gap`` or per-read keyword arguments, use the default path
  and return ``bytes``.
- Like ``cat_file(..., concurrency=N)``, one range is read with several
  requests and no pinned generation, so an object that is overwritten during
  the read can return mixed content.
- A pool that loses a worker is replaced, and the call is retried once.
- The option is POSIX only.
