@echo off
setlocal
set ROOT=%~dp0
python -m bonsai_npu.runner %*
