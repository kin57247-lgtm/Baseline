@echo off
setlocal
set "PY=D:\Software\Anaconda\envs\jxc-rag\python.exe"
if not exist "%PY%" (
    echo Cannot find jxc-rag Python.
    exit /b 1
)
"%PY%" -B -X utf8 -u "%~dp0run_ectqa_retry502.py" %*
exit /b %errorlevel%
