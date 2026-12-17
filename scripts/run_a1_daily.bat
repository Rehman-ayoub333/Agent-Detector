@echo off
REM AgentDoctor - the cheap arm's daily slice of the Groq free tier (DEC-070).
REM
REM Run by hand, or once a day from Windows Task Scheduler. See docs/RUN_DAILY.md.
REM It is safe to run twice in one day: the second run finds the quota spent and stops.
REM
REM Keys come from .env, which this script never reads and never prints (DEC-059).

setlocal

REM The repository root is this script's parent directory, so the task works from any folder.
set "REPO=%~dp0.."
cd /d "%REPO%" || exit /b 1

if not exist "logs\" mkdir "logs"

REM A dated log per day, appended to, so a failed night leaves evidence behind.
REM The date and time come from PowerShell: `wmic` is deprecated and is absent from
REM current Windows 11 images, where the old parse left TODAY empty.
REM The start time is logged too, so the 08:30 schedule can be verified from the log alone.
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"`) do set "TODAY=%%I"
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "Get-Date -Format HH:mm:ss"`) do set "STARTED=%%I"

echo [%TODAY% %STARTED%] starting A1 daily run >> "logs\a1_daily.log"
uv run python -m agentdoctor.run_a1_daily >> "logs\a1_daily.log" 2>&1
set "RC=%ERRORLEVEL%"
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "Get-Date -Format HH:mm:ss"`) do set "ENDED=%%I"
echo [%TODAY% %ENDED%] finished with exit code %RC% (started %STARTED%) >> "logs\a1_daily.log"

endlocal & exit /b %RC%
