@echo off
setlocal
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
python -m npu_deli.cli %*
