#!/usr/bin/env bash

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON="$PWD/.venv/bin/python3"

case "${1:-}" in
    schelling)
        INTEGRATOR="schelling/MV_python_integrator_schelling.py"
        QUERY="schelling/avgQuantities_schelling.multiquatex"
        LOG_ROOT="$PWD/schelling/schelling_logs"

        export SCHELLING_LOG_DIR="$LOG_ROOT"

        OPTIONS=(-d1 0.1 -mvad 7E-3 -wm 2 -pw 1 -nb 128 -ibs 8)
        ;;

    boids)
        INTEGRATOR="boids/MV_python_integrator_boids.py"
        QUERY="boids/boid_flockers.multiquatex"
        LOG_ROOT="$PWD/boids/boids_logs"

        export BOIDS_LOG_DIR="$LOG_ROOT"

        OPTIONS=(-d1 1 -ms 600)
        ;;

    *)
        echo "Usage: $0 {schelling|boids}" >&2
        exit 2
        ;;
esac

mkdir -p "$LOG_ROOT"

# Preliminary checks
"$PYTHON" -c 'import py4j, numpy, mesa'
"$PYTHON" -m py_compile "$INTEGRATOR"

# MultiVeStA execution
java -jar multivesta.jar -c \
    -m "$INTEGRATOR" \
    -sm true \
    -f "$QUERY" \
    -l 1 \
    -sots 1 \
    -sd vesta.python.simpy.SimPyState \
    -vp false \
    -bs 30 \
    -a 0.05 \
    -otherParams "$PYTHON" \
    -ir 1 \
    "${OPTIONS[@]}" \
    -op "$LOG_ROOT" \
    -pall end \
    2>&1 | tee "$LOG_ROOT/execution_$(date +%Y%m%d_%H%M%S).log"