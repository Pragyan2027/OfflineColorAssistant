
import subprocess
import sys
import time
import psutil


command = [
    sys.executable,
    "main.py",
    "--input",
    "test_images",
    "--output",
    "results/benchmark_results.csv"
]

start_time = time.perf_counter()

process = subprocess.Popen(command)

parent = psutil.Process(process.pid)

cpu_cores = psutil.cpu_count(logical=True) or 1

peak_ram = 0

tracked_processes = {}

cpu_samples = []

while process.poll() is None:

    try:

        processes = [parent] + parent.children(
            recursive=True
        )

    except psutil.NoSuchProcess:

        break

    total_ram = 0
    total_cpu = 0

    for proc in processes:

        try:

            if proc.pid not in tracked_processes:

                tracked_processes[proc.pid] = proc

                proc.cpu_percent(interval=None)

            else:

                proc = tracked_processes[proc.pid]

                total_cpu += proc.cpu_percent(
                    interval=None
                )

            total_ram += (
                proc.memory_info().rss / (1024 ** 2)
            )

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied
        ):

            continue

    peak_ram = max(peak_ram, total_ram)

    cpu_samples.append(total_cpu / cpu_cores)

    time.sleep(0.1)

process.wait()

total_time = time.perf_counter() - start_time

average_cpu = (
    sum(cpu_samples) / len(cpu_samples)
    if cpu_samples else 0
)

peak_cpu = max(cpu_samples, default=0)

print("\n========== PERFORMANCE REPORT ==========")

print(f"Total execution time: {total_time:.4f} seconds")

print(f"Logical CPU cores: {cpu_cores}")

print(f"Average CPU usage: {average_cpu:.2f}%")

print(f"Peak CPU usage: {peak_cpu:.2f}%")

print(f"Peak RAM usage: {peak_ram:.2f} MB")

print(f"Exit code: {process.returncode}")

print("========================================")
