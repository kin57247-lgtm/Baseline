@echo off
call "%~dp0run_timeqa.cmd" build %*
exit /b %errorlevel%
