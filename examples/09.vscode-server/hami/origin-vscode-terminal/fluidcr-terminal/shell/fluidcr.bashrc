# The rcfile of every trainer terminal. trainer-shell copies it into the
# trainer as ~/.fluidcr/bashrc each time it opens one, so edit it here; a copy
# edited in the container is overwritten by the next terminal.
#
# Login-shell setup first (~/.profile sources ~/.bashrc and conda).
[ -f "$HOME/.profile" ] && . "$HOME/.profile"
# `python <script>.py` typed here would hang off this exec session,
# outside the tree a container checkpoint dumps. These functions
# run it under PID 1 through fluidcr-launcher instead, while its output
# still streams here, Ctrl+C still stops it and $? is still its exit
# status. `command python ...` bypasses them.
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
    echo "FluidCR: a job is already running (launcher PID $running); stop it first." >&2
    return 1
  fi
  mkdir -p "$HOME/logs"
  rm -f "$state.pid" "$state.rc"
  # setsid -f always forks, so the job is reparented to PID 1 at once.
  # Its stdio must not be this terminal's pty, or the dump fails on it.
  # The bash stays as group leader only to record the exit status. It
  # traps the stop signals with a no-op rather than ignoring them, since
  # an ignored signal would be inherited by the job, and the trap runs
  # only after the job has ended.
  setsid -f bash -c '
    echo $$ > "$0.pid"
    trap : INT HUP TERM
    fluidcr-launcher --debug "$@"
    echo $? > "$0.rc"
  ' "$state" "$@" </dev/null >"$state.log" 2>&1
  while [ ! -s "$state.pid" ]; do sleep 0.1; done
  _fluidcr_follow "$(cat "$state.pid")" 1
}

# Following a job is claimed with this lock, which the follower holds for
# as long as it follows. Two terminals following one job would each stop it
# when closed, and two terminals reaching for a waiting job at the same
# moment is what a reload does: the editor opens its default terminal while
# the extension looks for the job too.
_fluidcr_lock=$HOME/.fluidcr/follow.lock

# Streams the job's log from byte $2 on until the job is gone, then
# returns its exit status and removes the log; with $3, shows the log up
# to byte $2 first. The subshell is the terminal's foreground job, so
# Ctrl+C lands on it, and it passes the signal on to the job's whole
# process group. tail, started in the background, ignores SIGINT: it keeps
# printing the job's shutdown output and exits by itself once the job is
# gone. SIGHUP means the terminal is gone; see _fluidcr_hangup. SIGUSR1
# means only its window is gone; see _fluidcr_handoff.
#
# The lock is taken before anything is shown, by the subshell, so the job
# never inherits it and the shell above never holds it. If another terminal
# has it, this returns 1 at once with _fluidcr_taken set.
_fluidcr_follow() {
  local pid=$1 from=$2 state=$HOME/logs/train rc
  _fluidcr_taken=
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
    trap '_fluidcr_hangup "$pid" "$state"' HUP
    trap '_fluidcr_handoff "$pid" "$state" "$!"' USR1
    tail -c +"$from" -f --pid="$pid" "$state.log" &
    while kill -0 $! 2>/dev/null; do wait $!; done
  )
  case $? in
    # Handed over: the job, its log and its exit status now belong to the
    # terminal that took it, and this session has nothing left to show.
    200) exit 129 ;;
    201) _fluidcr_taken=1; return 1 ;;
  esac
  rc=1
  [ -s "$state.rc" ] && rc=$(cat "$state.rc")
  rm -f "$state.log" "$state.pid" "$state.rc"
  return "$rc"
}

# The terminal following the job went away: its tab was closed, the page
# reloaded or the connection dropped, and trainer-shell hung up this
# session. Stops the job the way closing an ordinary terminal would, as
# Ctrl+C, a second one after 30 s for a worker that ignored the first, then
# removes the log itself, since the shell that would have is already gone.
_fluidcr_hangup() {
  local pid=$1 state=$2 n=0
  kill -INT -- -"$pid" 2>/dev/null
  while kill -0 "$pid" 2>/dev/null; do
    n=$((n + 1))
    [ "$n" = 300 ] && kill -INT -- -"$pid" 2>/dev/null
    sleep 0.1
  done
  rm -f "$state.log" "$state.pid" "$state.rc"
  exit 129
}

# The window showing this terminal went away but the terminal was not
# closed: the page was reloaded, or the browser closed, and the two look the
# same from here. So this lets go of the job rather than stopping it: the
# log stops streaming here (tail is $3), the job counts as unfollowed, and
# the first terminal of a reloaded window takes it, as after a restore. The
# lock goes with it, once tail, which shares it, has exited. Once another
# terminal holds the lock this one leaves the job alone. If none has after
# 30 s, the window is taken as closed and the job is stopped as
# _fluidcr_hangup would. Exits 200 either way.
_fluidcr_handoff() {
  local pid=$1 state=$2 n=0
  trap '' HUP
  kill "$3" 2>/dev/null
  wait "$3" 2>/dev/null
  exec 9>&-
  while kill -0 "$pid" 2>/dev/null; do
    flock -n "$_fluidcr_lock" true || exit 200
    n=$((n + 1))
    [ "$n" = 60 ] && { (_fluidcr_hangup "$pid" "$state"); exit 200; }
    sleep 0.5
  done
  rm -f "$state.log" "$state.pid" "$state.rc"
  exit 200
}

# Reattaches this terminal to a job whose terminal is gone, typically
# after a restore: only the trainer is checkpointed, the editor's
# terminals are not. Shows the whole log, then behaves as if the job had
# been started here. --check only reports whether there is such a job:
# alive, and not already followed by another terminal. A terminal that
# reaches it first wins; this one then says so and returns 1, with
# _fluidcr_taken set.
fluidcr-attach() {
  local state=$HOME/logs/train pid size rc
  pid=$(cat "$state.pid" 2>/dev/null)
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

# trainer-shell attach hands over the exit status of the job it followed, so
# that $? at this shell's first prompt is the job's, as if it had run here.
# Last, since $? at the first prompt is that of the rcfile's last command.
case ${FLUIDCR_RC-} in
  '') ;;
  *[!0-9]*) unset FLUIDCR_RC ;;
  *) eval "unset FLUIDCR_RC; (exit $FLUIDCR_RC)" ;;
esac
