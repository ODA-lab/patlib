#!/bin/bash
cd /home/claude/patlib240
PY=.venv/bin/python
set -x
$PY hshape.py 300 > log_hshape.txt 2>&1
$PY htraj.py 200 > log_htraj.txt 2>&1
:
$PY htraj.py 200 1e-3 0.05 htraj_v05.json > log_htraj05.txt 2>&1
$PY amp_sweep.py > log_amp.txt 2>&1
$PY hopt_cap.py > log_hopt_cap.txt 2>&1
$PY hopt_cap_ms.py > log_hopt_cap_ms.txt 2>&1
$PY hgradcheck.py > log_grad.txt 2>&1
echo ALLDONE > done.flag
