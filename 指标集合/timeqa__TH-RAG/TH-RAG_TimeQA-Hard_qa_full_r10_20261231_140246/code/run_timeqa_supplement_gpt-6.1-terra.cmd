@echo off
call "%~dp0run_timeqa.cmd" supplement %*
exit /b %errorlevel%
