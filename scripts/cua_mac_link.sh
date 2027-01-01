#!/bin/sh
# Join a desktop driver on this machine and a command on another machine by their standard streams, so that the
# computer-use executor (python -m alicization.harness.cua --driver-stdio ...) can work on this desktop.
#
#   cua_mac_link.sh REMOTE_COMMAND [ARGUMENT...]
#
# REMOTE_COMMAND is what reaches the executor, usually "ssh -T HOST COMMAND...". The driver's output becomes its
# input and its output becomes the driver's input. What either side writes to standard error shows here: the
# executor says there what it is connected to and what it does.
#
# The script exits with the remote command's status. Ending it (Ctrl-C) ends both sides, and so does either side
# ending: nothing can be done on this desktop once the link is gone.
#
# Environment:
#   CUA_LINK_DRIVER   the driver command, split on spaces (default: cua-driver mcp --legacy-mcp)
#   CUA_LINK_GRACE    seconds the remote command is given to end after the driver has ended (default: 5)

set -u
set -f

if [ "$#" -lt 1 ]; then
    echo "usage: cua_mac_link.sh REMOTE_COMMAND [ARGUMENT...]" >&2
    exit 2
fi

driver=${CUA_LINK_DRIVER:-cua-driver mcp --legacy-mcp}
grace=${CUA_LINK_GRACE:-5}
case $grace in
    ''|*[!0-9]*) echo "cua_mac_link.sh: CUA_LINK_GRACE must be a whole number of seconds" >&2; exit 2 ;;
esac

program=
for word in $driver; do
    program=$word
    break
done
if [ -z "$program" ] || ! command -v "$program" >/dev/null 2>&1; then
    echo "cua_mac_link.sh: the driver command was not found: ${program:-(empty)}" >&2
    exit 127
fi

umask 077
dir=$(mktemp -d "${TMPDIR:-/tmp}/cua-link.XXXXXX") || {
    echo "cua_mac_link.sh: no temporary directory could be made" >&2
    exit 1
}
driver_pid=
remote_pid=
watch_pid=

tidy() {
    for pid in $watch_pid $remote_pid $driver_pid; do
        kill "$pid" 2>/dev/null
    done
    rm -rf "$dir"
}
trap tidy EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

if ! mkfifo "$dir/to-driver" "$dir/to-remote"; then
    echo "cua_mac_link.sh: no pipe could be made in $dir" >&2
    exit 1
fi

# Each side opens its input first, except that the remote side opens its output first: otherwise both would
# wait for the other to open the pipe it reads from.
$driver <"$dir/to-driver" >"$dir/to-remote" &
driver_pid=$!
"$@" >"$dir/to-driver" <"$dir/to-remote" &
remote_pid=$!

# When the driver has ended, the remote command is told by the end of its input. One that does not end on its
# own within the grace period is ended.
(
    while kill -0 "$driver_pid" 2>/dev/null; do
        sleep 1
    done
    sleep "$grace"
    kill "$remote_pid" 2>/dev/null
) </dev/null >/dev/null 2>&1 &
watch_pid=$!

wait "$remote_pid"
status=$?
remote_pid=
exit "$status"
