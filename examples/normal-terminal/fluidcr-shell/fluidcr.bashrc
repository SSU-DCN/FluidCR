# The rcfile of every interactive SSH session on cnlab-sshd-gpu. The init
# container copies it to /remote-dev/fluidcr.bashrc and session-shell loads it
# with `bash --rcfile`, so edit it here; a copy edited in the container is
# overwritten the next time the pod starts.
#
# Adapted from fluidcr-terminal/shell/fluidcr.bashrc in
# ../../vscode-server/hami/origin-vscode-terminal. Two deliberate differences,
# both because the terminal here lives inside the container that gets dumped
# rather than outside it; see the header of session-shell.

# `bash --rcfile X` reads X instead of ~/.bashrc, so read it here to keep the
# session exactly as it was before this file existed. ~/.profile is NOT read:
# cnlab-sshd starts a plain shell rather than a login shell on purpose, which
# is what keeps the container's PATH, conda and HAMi variables intact.
[ -f "$HOME/.bashrc" ] && . "$HOME/.bashrc"

# `python <script>.py` typed here would hang off this session: it would die
# with the connection, and its output would live on a pty no later session can
# reach. These functions run it under PID 1 through fluidcr-launcher instead,
# writing to a log file a later session can pick up, while the output still
# streams here, Ctrl+C still stops it and $? is still its exit status.
# `command python ...` bypasses them.
#
# Measured 2026-10-21 on gpu-1: a dump does NOT fail over the pty itself. The
# kubelet checkpoint succeeded on a restored pod with an SSH session attached,
# its pty held by tail and its TCP socket ESTABLISHED. Both ends of the pty are
# inside this container, unlike the editor case this file came from, where the
# master belongs to conmon on the host. What does break the restore is a live
# CUDA worker: it holds an fd on the HAMi shared region under the checkpoint's
# pod UID, a path the new pod does not have. Park the job first; see the
# procedure in ../restore-pod-gpu.yaml.
python()  { _fluidcr_python python "$@"; }
python3() { _fluidcr_python python3 "$@"; }

_fluidcr_python() {
  local py=$1 a unbuffered=-u
  shift
  for a in "$@"; do
    case $a in
      -c|-m) break ;;
      -u) unbuffered= ;;
      -*) ;;
      *.py) _fluidcr_run "$py" $unbuffered "$@"; return ;;
      *) break ;;
    esac
  done
  command "$py" "$@"
}

_fluidcr_run() {
  local state=$HOME/logs/train running
  # A second job would truncate the log the first one still holds open,
  # and CRIU refuses to restore a file whose size changed after the dump.
  running=$(pgrep -f '^[^ ]*python[^ ]* [^ ]*/fluidcr-launcher( |$)' | head -n 1)
  if [ -n "$running" ]; then
    echo "FluidCR: a job is already running (launcher PID $running); stop it with fluidcr-stop." >&2
    return 1
  fi
  mkdir -p "$HOME/logs" "$HOME/.fluidcr"
  rm -f "$state.pid" "$state.rc"
  # setsid -f always forks, so the job is reparented to PID 1 (tini) at once
  # and outlives this session. Its stdio goes to the log rather than this
  # session's pty, so the job neither dies with the connection nor loses its
  # output to a terminal nobody can reattach to.
  # The bash stays as group leader only to record the
  # exit status. It traps the stop signals with a no-op rather than ignoring
  # them, since an ignored signal would be inherited by the job, and the trap
  # runs only after the job has ended.
  setsid -f bash -c '
    echo $$ > "$0.pid"
    trap : INT HUP TERM
    fluidcr-launcher --debug "$@"
    echo $? > "$0.rc"
  ' "$state" "$@" </dev/null >"$state.log" 2>&1
  while [ ! -s "$state.pid" ]; do sleep 0.1; done
  _fluidcr_follow "$(cat "$state.pid")" 1
}

# Following a job is claimed with this lock, which the follower holds for as
# long as it follows. Two sessions following one job would each react to the
# other's Ctrl+C, and two sessions reaching for a waiting job at the same
# moment is what two `ssh` commands at once would do.
_fluidcr_lock=$HOME/.fluidcr/follow.lock

# Streams the job's log from byte $2 on until the job is gone, then returns
# its exit status and removes the log; with $3, shows the log up to byte $2
# first. The subshell is the session's foreground job, so Ctrl+C lands on it,
# and it passes the signal on to the job's whole process group. tail, started
# in the background, ignores SIGINT: it keeps printing the job's shutdown
# output and exits by itself once the job is gone. SIGHUP means the SSH client
# is gone; see _fluidcr_detach.
#
# The lock is taken before anything is shown, by the subshell, so the job
# never inherits it and the shell above never holds it. If another session has
# it, this returns 1 at once with _fluidcr_taken set.
_fluidcr_follow() {
  local pid=$1 from=$2 state=$HOME/logs/train rc
  _fluidcr_taken=
  mkdir -p "$HOME/.fluidcr"
  (
    exec 9>"$_fluidcr_lock"
    flock -n 9 || exit 201
    if [ -n "$3" ]; then
      head -c "$((from - 1))" "$state.log"
      if ls "${FLUIDCR_CHECKPOINT_DIR:-/checkpoint}"/*/lock >/dev/null 2>&1; then
        echo "FluidCR: the job is parked at a checkpoint; run 'fluidcr-ctrl resume --all' to continue it."
      fi
    fi
    trap 'kill -INT -- -$pid 2>/dev/null' INT
    trap '_fluidcr_detach "$!"' HUP
    tail -c +"$from" -f --pid="$pid" "$state.log" &
    while kill -0 $! 2>/dev/null; do wait $!; done
  )
  case $? in
    # Detached: the SSH session is going away and the job stays. Nothing is
    # removed, so the next session can pick it up with fluidcr-attach.
    200) exit 129 ;;
    201) _fluidcr_taken=1; return 1 ;;
  esac
  rc=1
  [ -s "$state.rc" ] && rc=$(cat "$state.rc")
  rm -f "$state.log" "$state.pid" "$state.rc"
  return "$rc"
}

# The SSH client went away: the connection dropped, the terminal was closed,
# or `exit` was typed while following. This LETS GO of the job rather than
# stopping it, which is where this file parts company with the editor version
# it came from. An SSH connection drops for reasons that have nothing to do
# with the job, and a checkpoint is taken with nobody connected, so losing the
# connection must not lose the work. Use fluidcr-stop to actually stop one.
#
# The lock goes with the follower, once tail, which shares it, has exited.
_fluidcr_detach() {
  trap '' HUP
  kill "$1" 2>/dev/null
  wait "$1" 2>/dev/null
  exec 9>&-
  exit 200
}

# Reattaches this session to a job whose follower is gone: after a dropped
# connection, after `exit`, or after a restore, since the checkpoint brings
# the job back but no SSH session with it. Shows the whole log, then behaves
# as if the job had been started here. --check only reports whether there is
# such a job: alive, and not already followed. A session that reaches it first
# wins; this one then says so and returns 1, with _fluidcr_taken set.
fluidcr-attach() {
  local state=$HOME/logs/train pid size rc
  pid=$(cat "$state.pid" 2>/dev/null)
  mkdir -p "$HOME/.fluidcr"
  if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null \
      || ! flock -n "$_fluidcr_lock" true; then
    [ "$1" = --check ] || echo "FluidCR: no job to attach to." >&2
    return 1
  fi
  [ "$1" = --check ] && return 0
  # Split at a fixed byte, so a line written meanwhile is neither lost
  # nor shown twice.
  size=$(stat -c %s "$state.log")
  _fluidcr_follow "$pid" "$(expr "$size" + 1)" show
  rc=$?
  [ -n "$_fluidcr_taken" ] && echo "FluidCR: no job to attach to." >&2
  return "$rc"
}

# Stops the running job, whether this session follows it or not. Ctrl+C while
# following does the same thing; this exists because closing the session no
# longer does. SIGINT to the whole process group, so the launcher and its
# worker both get it, then a second one after 30 s for a worker that ignored
# the first.
fluidcr-stop() {
  local state=$HOME/logs/train pid n=0
  pid=$(cat "$state.pid" 2>/dev/null)
  if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
    echo "FluidCR: no job is running." >&2
    return 1
  fi
  kill -INT -- -"$pid" 2>/dev/null
  while kill -0 "$pid" 2>/dev/null; do
    n=$((n + 1))
    [ "$n" = 300 ] && kill -INT -- -"$pid" 2>/dev/null
    sleep 0.1
  done
  # Only the follower removes these; with none, this session does.
  flock -n "$_fluidcr_lock" true && rm -f "$state.log" "$state.pid" "$state.rc"
}

# session-shell hands over the exit status of the job it attached to, so that
# $? at this shell's first prompt is the job's, as if it had run here. Last,
# since $? at the first prompt is that of the rcfile's last command.
case ${FLUIDCR_RC-} in
  '') ;;
  *[!0-9]*) unset FLUIDCR_RC ;;
  *) eval "unset FLUIDCR_RC; (exit $FLUIDCR_RC)" ;;
esac
