@echo off
call "%~dp0run_timeqa.cmd" qa %*
exit /b %errorlevel%
