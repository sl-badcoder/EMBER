PIDS=$(pgrep -f 'bash ./run_bench_llama\.sh')

if [ -z "$PIDS" ]; then
    echo "No run_bench.sh process found."
    exit 1
fi

if [ "$(echo "$PIDS" | wc -l)" -ne 1 ]; then
    echo "Multiple run_bench.sh processes found:"
    pgrep -af 'bash ./run_bench_llama\.sh'
    exit 1
fi

PID="$PIDS"
PGID=$(ps -o pgid= -p "$PID" | tr -d ' ')
SHELL_PGID=$(ps -o pgid= -p $$ | tr -d ' ')

echo "Found:"
ps -o pid,ppid,pgid,etime,cmd -p "$PID"

if [ -z "$PGID" ] || [ "$PGID" = "$SHELL_PGID" ]; then
    echo "ERROR: Refusing to kill PGID '$PGID' because it is empty or matches this shell."
    exit 1
fi

echo "Stopping process group $PGID..."
kill -TERM -- "-$PGID"

sleep 5

if ps -eo pgid= | tr -d ' ' | grep -qx "$PGID"; then
    echo "Processes still alive. Sending SIGKILL..."
    kill -KILL -- "-$PGID"
else
    echo "Stopped cleanly."
fi
