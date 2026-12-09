#!/bin/bash
# Proof search on the agent_split test claims (budget 1000, JOBS 2, PARALLEL 16,
# expandable_segments), the settings used for every model in the paper.
#   bash search.sh NAME CKPT [extra eval_test args, e.g. --parts A,B,C --jobs 1]
set -u
NAME=$1; CKPT=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
R=$(dirname "$HERE")                                  # repository root
AIFOL=${AIFOL:-~/ai-fol}                            # ai-fol checkout with patches/aifol-1116.patch applied
UNIT=${UNIT:-~/units/isa_all_but_constructible}     # the translated corpus
SPLIT=$R/data/split.tsv.gz
E=$R/eval/eval_test.py
O=$HERE/search/$NAME
BUDGET=${BUDGET:-1000}; JOBS=${JOBS:-2}; PARALLEL=${PARALLEL:-16}
export PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $O
( while true; do echo "$(date '+%H:%M:%S') $(free -g | awk '/Mem:/{print $3, $7}')"; sleep 30; done ) > $O/mem.log &
MP=$!
T0=$(date +%s)
python3 $E --aifol $AIFOL --unit $UNIT --split $SPLIT --column agent_split --value test --policy $CKPT \
    --budget $BUDGET --parallel $PARALLEL --out $O --jobs $JOBS "$@" > $O/run.out 2>&1
RC=$?
kill $MP 2>/dev/null
echo "exit $RC, $(( ($(date +%s) - T0) / 60 )) min, policy $CKPT, budget $BUDGET, jobs $JOBS, parallel $PARALLEL, args: $*" >> $O/run.out
echo "peak used RAM (GB): $(awk '{print $2}' $O/mem.log | sort -n | tail -1) of $(free -g | awk '/Mem:/{print $2}')" >> $O/run.out
tail -12 $O/run.out
