#!/usr/bin/env bash

##########
#PREAMBLE#
##########

# Dependencies:
# uv add numpy matplotlib py4j networkx mesa

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON="$PWD/.venv/bin/python3"
ANALYSIS="${1:-transient}"

#########################################
#Analysis of Schelling segregation model#
#########################################

case "$ANALYSIS" in
    transient)
        QUERY="schelling/avgQuantities_schelling.multiquatex"
        ;;
    autoRD)
        QUERY="schelling/avgQuantities_schellingAutoRD.multiquatex"
        ;;
    autoBM)
        QUERY="schelling/avgQuantities_schellingAutoBM.multiquatex"
        ;;
    *)
        echo "Usage: $0 [transient|autoRD|autoBM]" >&2
        exit 2
        ;;
esac

INTEGRATOR="schelling/MV_python_integrator_schelling.py"

# Preliminary checks
[[ -x "$PYTHON" ]] || {
    echo "Python not found: $PYTHON" >&2
    exit 1
}

for FILE in multivesta.jar "$QUERY" "$INTEGRATOR"; do
    [[ -f "$FILE" ]] || {
        echo "File not found: $FILE" >&2
        exit 1
    }
done

#######################
#Logging configuration#
#######################

LOG_ROOT="$PWD/schelling/schelling_logs/$ANALYSIS"

mkdir -p "$LOG_ROOT"

OUTPUT=$(mktemp -d "$LOG_ROOT/$(date +%Y%m%d_%H%M%S)_XXXXXXXX")

export SCHELLING_LOG_DIR="$OUTPUT/simulations"

mkdir -p "$SCHELLING_LOG_DIR" "$OUTPUT/results"

####################
#MultiVeStA analysis#
####################

java -jar multivesta.jar -c \
    -m "$INTEGRATOR" \
    -sm true \
    -f "$QUERY" \
    -l 1 \
    -sots 1 \
    -sd vesta.python.simpy.SimPyState \
    -vp true \
    -bs 30 \
    -d1 0.1 \
    -a 0.05 \
    -otherParams "$PYTHON" \
    -ir 1 \
    -mvad 7E-3 \
    -wm 2 \
    -pw 1 \
    -nb 128 \
    -ibs 8 \
    -op "$OUTPUT/results" \
    -pall end \
    2>&1 | tee "$OUTPUT/execution.log"