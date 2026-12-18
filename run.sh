#!/bin/sh
# Append the command to results/commands.log with a timestamp, then run it.
mkdir -p results
echo "$(date '+%Y-%m-%d %H:%M:%S') | $*" >> results/commands.log
exec "$@"
