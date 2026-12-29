"""User-space nightly scheduler for the crypto-radar batch backfill.

Runs as a normal user daemon so it inherits filesystem permissions (e.g. for
an external volume on macOS where launchd-spawned jobs may be denied access).

Behavior: wait until TRIGGER_HOUR:TRIGGER_MINUTE local time, run
`nightly_batch.sh`, and repeat daily. Sleeps in <=1h chunks and re-checks, so
a system sleep that overshoots the trigger time still runs a catch-up pass.

Optional environment variables:
  RADAR_PROJ              Project root directory (defaults to script directory)
  RADAR_NIGHTLY_HOUR      Trigger hour in 0-23 (default: 0)
  RADAR_NIGHTLY_MINUTE    Trigger minute in 0-59 (default: 30)
  NIGHTLY_BATCH_MAX_HOURS Max batch runtime window in hours (default: 8)
"""
import datetime as dt
import os
import subprocess
import time

PROJ = os.environ.get('RADAR_PROJ') or os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(PROJ, 'data')
SCHED_LOG = os.path.join(DATA, 'scheduler.log')
BATCH_LOG = os.path.join(DATA, 'batch.log')
MAX_HOURS = float(os.environ.get('NIGHTLY_BATCH_MAX_HOURS', '8'))
TRIGGER_HOUR = int(os.environ.get('RADAR_NIGHTLY_HOUR', '0'))
TRIGGER_MINUTE = int(os.environ.get('RADAR_NIGHTLY_MINUTE', '30'))


def log(msg):
    os.makedirs(DATA, exist_ok=True)
    with open(SCHED_LOG, 'a') as f:
        f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} scheduler {msg}\n")


def run_batch():
    env = {k: v for k, v in os.environ.items()
           if k not in ('PYTHONPATH', 'PYTHONHOME')}
    base_path = env.get('PATH', '/usr/bin:/bin')
    extra = '/usr/local/bin:/opt/homebrew/bin'
    if '/usr/local/bin' not in base_path:
        env['PATH'] = f"{extra}:{base_path}"
    env['NIGHTLY_BATCH_MAX_HOURS'] = str(MAX_HOURS)
    cmd = ['/bin/bash', os.path.join(PROJ, 'nightly_batch.sh')]
    log(f"START nightly batch via nightly_batch.sh (--max-hours {MAX_HOURS})")
    os.makedirs(DATA, exist_ok=True)
    with open(BATCH_LOG, 'a') as lf:
        res = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=PROJ)
    log(f"DONE nightly batch (exit {res.returncode})")


def main():
    os.chdir(PROJ)
    last_run = dt.datetime.now().date()   # don't fire on launch; first run = next trigger
    log(f"scheduler started (first run at next {TRIGGER_HOUR:02d}:{TRIGGER_MINUTE:02d})")
    while True:
        now = dt.datetime.now()
        target = now.replace(hour=TRIGGER_HOUR, minute=TRIGGER_MINUTE,
                             second=0, microsecond=0)
        if now >= target and last_run != now.date():
            last_run = now.date()
            run_batch()
        now2 = dt.datetime.now()
        nxt = now2.replace(hour=TRIGGER_HOUR, minute=TRIGGER_MINUTE,
                           second=0, microsecond=0)
        if nxt <= now2:
            nxt += dt.timedelta(days=1)
        time.sleep(min((nxt - now2).total_seconds(), 3600))


if __name__ == '__main__':
    main()
