from typing import Any


def recommended_processing_policy(capabilities: dict[str, Any]) -> dict[str, Any]:
    effective_ram = capabilities.get("effective_ram_bytes")
    available = capabilities.get("ram_available_bytes")
    storage = capabilities.get("storage_free_bytes")
    tile_size = 128
    max_concurrency = 1
    cpu_threads = capabilities.get("cpu_cores") or 1
    cpu_threads = min(4, cpu_threads)

    if effective_ram is not None:
        if effective_ram < 2 * 1024 * 1024 * 1024:
            tile_size = 64
            cpu_threads = min(2, cpu_threads)
        elif effective_ram < 4 * 1024 * 1024 * 1024:
            tile_size = 96
            cpu_threads = min(3, cpu_threads)

    if storage is not None and storage < 2 * 1024 * 1024 * 1024:
        max_concurrency = 1

    return {
        "tile_size": tile_size,
        "max_concurrency": max_concurrency,
        "cpu_threads": cpu_threads,
        "memory_constraint": "cgroup-or-ram-limited" if effective_ram is not None and effective_ram != available else "unreported",
        "effective_ram_bytes": effective_ram,
        "storage_free_bytes": storage,
    }
