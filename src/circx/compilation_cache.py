"""Opt-in persistent XLA compilation cache.

circx compiles the whole integration into a single XLA program via ``lax.scan``.
That program is expensive to build and cheap to run: measured on ethylene,
compilation is 250-630 ms against a 33-93 ms run, so a fresh process spends most
of its time compiling something it has already compiled before.

JAX can persist compiled executables across processes, but it is off by default.
Enabling it is worth ~3.2x on the first call:

    cache off        0.57 / 0.55 s
    cache on, cold   0.56 s   (populating)
    cache on, warm   0.19 / 0.17 s

The cache stores compiled binaries keyed on the computation, the backend and the
jaxlib version, so results are bit-identical -- it re-uses the same executable
rather than producing a different one. Roughly 2.3 MB / 547 entries for one
mechanism.

This is OPT-IN on purpose. Turning it on implicitly would write to a user's disk
without being asked, and would make a library import have a filesystem side
effect. Enable it explicitly:

    import circx as crx
    crx.enable_compilation_cache()            # default location
    crx.enable_compilation_cache("build/xla-cache")  # or choose a directory

or set ``CIRCX_COMPILATION_CACHE_DIR`` in the environment and call
``enable_compilation_cache()`` with no argument.

Must be called BEFORE the first compilation to have any effect; JAX reads these
settings when it compiles.
"""
import os

_ENABLED = None


def default_cache_dir():
    """Where the cache goes if the caller does not say.

    Honours CIRCX_COMPILATION_CACHE_DIR, then XDG_CACHE_HOME, then ~/.cache.
    """
    env = os.environ.get("CIRCX_COMPILATION_CACHE_DIR")
    if env:
        return os.path.expanduser(env)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache")
    return os.path.join(base, "circx", "jax_compilation_cache")


def enable_compilation_cache(cache_dir=None, min_entry_size_bytes=0,
                             min_compile_time_secs=0.0, verbose=False):
    """Turn on JAX's persistent compilation cache. Returns the directory used.

    Parameters
    ----------
    cache_dir : str or None
        Where to store compiled executables. Defaults to ``default_cache_dir()``.
    min_entry_size_bytes, min_compile_time_secs
        JAX declines to cache entries below these thresholds. The JAX defaults
        are non-zero and skip most of circx's programs, so both default to 0
        here -- without that the cache appears to work but stays nearly empty.
    verbose : bool
        Print the directory that was configured.

    Notes
    -----
    Call before the first compilation. Calling afterwards is harmless but will
    not retroactively cache anything already built in this process.
    """
    global _ENABLED
    import jax

    cache_dir = os.path.expanduser(cache_dir) if cache_dir else default_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", cache_dir)
    # These two are the reason a naively-enabled cache looks like it does
    # nothing: JAX's defaults exclude small/fast-to-compile executables, and
    # many of circx's fall under them.
    jax.config.update("jax_persistent_cache_min_entry_size_bytes",
                      int(min_entry_size_bytes))
    jax.config.update("jax_persistent_cache_min_compile_time_secs",
                      float(min_compile_time_secs))
    _ENABLED = cache_dir
    if verbose:
        print(f"circx: persistent XLA compilation cache -> {cache_dir}")
    return cache_dir


def compilation_cache_dir():
    """The directory in use, or None if the cache was never enabled here."""
    return _ENABLED


def cache_stats(cache_dir=None):
    """(n_entries, total_bytes) for the cache directory, for diagnostics."""
    d = cache_dir or _ENABLED or default_cache_dir()
    if not os.path.isdir(d):
        return 0, 0
    n = tot = 0
    for dp, _dn, fns in os.walk(d):
        for fn in fns:
            try:
                tot += os.path.getsize(os.path.join(dp, fn))
                n += 1
            except OSError:
                pass
    return n, tot
