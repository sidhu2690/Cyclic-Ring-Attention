"""Optional duty-cycle runner for machines that need scheduled cooldowns."""

import argparse
import os
import signal
import subprocess
import time


def read_temperature(gpu_index):
  command = [
    "nvidia-smi",
    f"--id={gpu_index}",
    "--query-gpu=temperature.gpu",
    "--format=csv,noheader,nounits",
  ]
  try:
    output = subprocess.check_output(command, text=True, timeout=10).strip()
    return int(output.splitlines()[0])
  except (OSError, subprocess.SubprocessError, ValueError):
    return None


def wait_for_temperature(gpu_index, threshold, poll_seconds, timeout_seconds=None):
  deadline = (
    None if timeout_seconds is None else time.monotonic() + timeout_seconds
  )
  while threshold is not None:
    temperature = read_temperature(gpu_index)
    if temperature is None or temperature <= threshold:
      return temperature
    if deadline is not None and time.monotonic() >= deadline:
      print(
        f"[thermal] GPU {gpu_index} is still at {temperature}C after "
        f"the cooldown wait; restarting with the active guard",
        flush=True,
      )
      return temperature
    print(
      f"[thermal] waiting for GPU {gpu_index}: {temperature}C > {threshold}C",
      flush=True,
    )
    remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
    time.sleep(
      poll_seconds if remaining is None else min(poll_seconds, remaining)
    )
  return read_temperature(gpu_index)


def stop_process(process):
  try:
    os.killpg(process.pid, signal.SIGTERM)
  except ProcessLookupError:
    process.wait()
    return
  try:
    process.wait(timeout=20)
  except subprocess.TimeoutExpired:
    try:
      os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
      pass
    process.wait()


def run_process_window(
  command,
  work_seconds,
  gpu_index,
  temperature_threshold,
  poll_seconds,
):
  environment = os.environ.copy()
  if gpu_index is not None:
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
  process = subprocess.Popen(
    command,
    start_new_session=True,
    env=environment,
  )
  previous_handlers = {}

  def stop_on_signal(signum, _frame):
    if process.poll() is None:
      stop_process(process)
    raise SystemExit(128 + signum)

  for signum in (signal.SIGINT, signal.SIGTERM):
    previous_handlers[signum] = signal.signal(signum, stop_on_signal)
  deadline = time.monotonic() + work_seconds
  try:
    while True:
      try:
        return process.wait(timeout=poll_seconds)
      except subprocess.TimeoutExpired:
        temperature = read_temperature(gpu_index)
        if (
          temperature_threshold is not None
          and temperature is not None
          and temperature > temperature_threshold
        ):
          stop_process(process)
          print(
            f"[thermal] GPU {gpu_index} reached {temperature}C > "
            f"{temperature_threshold}C; stopping early",
            flush=True,
          )
          return None
        if time.monotonic() >= deadline:
          stop_process(process)
          return None
  finally:
    for signum, handler in previous_handlers.items():
      signal.signal(signum, handler)


def run_cycle(
  command,
  work_seconds,
  cooldown_seconds,
  max_cycles,
  gpu_index,
  temperature_threshold,
  poll_seconds,
):
  cycle = 0
  while max_cycles is None or cycle < max_cycles:
    cycle += 1
    wait_for_temperature(
      gpu_index,
      temperature_threshold,
      poll_seconds,
      timeout_seconds=cooldown_seconds,
    )
    print(
      f"[thermal] cycle {cycle}: running for at most {work_seconds}s on GPU {gpu_index}",
      flush=True,
    )
    return_code = run_process_window(
      command,
      work_seconds,
      gpu_index,
      temperature_threshold,
      poll_seconds,
    )
    if return_code is not None:
      print(f"[thermal] command exited with {return_code}", flush=True)
      return return_code
    print(f"[thermal] cooling for {cooldown_seconds}s", flush=True)
    time.sleep(cooldown_seconds)
  return 0


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--work-seconds", type=int, default=5400)
  parser.add_argument("--cooldown-seconds", type=int, default=600)
  parser.add_argument("--max-cycles", type=int)
  parser.add_argument("--gpu-index", type=int)
  parser.add_argument("--temperature-threshold", type=int, default=97)
  parser.add_argument("--temperature-poll-seconds", type=int, default=30)
  parser.add_argument("command", nargs=argparse.REMAINDER)
  arguments = parser.parse_args()
  command = arguments.command
  if command and command[0] == "--":
    command = command[1:]
  if not command:
    parser.error("a command is required after --")
  if arguments.work_seconds <= 0 or arguments.cooldown_seconds < 0:
    parser.error("durations must be nonnegative and work must be positive")
  if arguments.temperature_poll_seconds <= 0:
    parser.error("temperature poll duration must be positive")
  gpu_index = arguments.gpu_index
  if gpu_index is None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    gpu_index = int(visible)
  raise SystemExit(
    run_cycle(
      command,
      arguments.work_seconds,
      arguments.cooldown_seconds,
      arguments.max_cycles,
      gpu_index,
      arguments.temperature_threshold,
      arguments.temperature_poll_seconds,
    )
  )


if __name__ == "__main__":
  main()
