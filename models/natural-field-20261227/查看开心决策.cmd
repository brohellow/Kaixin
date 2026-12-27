@echo off
cd /d "%~dp0"
python -B -X utf8 pilot.py %*
pause
