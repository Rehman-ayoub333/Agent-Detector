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
for /f "tokens=2 delims==" %%I in ('wmic os get LocalDateTime /value') do set "LDT=%%I"
set "TODAY=%LDT:~0,4%-%LDT:~4,2%-%LDT:~6,2%"

echo [%TODAY%] starting A1 daily run >> "logs\a1_daily.log"
uv run python -m agentdoctor.run_a1_daily >> "logs\a1_daily.log" 2>&1
set "RC=%ERRORLEVEL%"
echo [%TODAY%] finished with exit code %RC% >> "logs\a1_daily.log"

endlocal & exit /b %RC%
