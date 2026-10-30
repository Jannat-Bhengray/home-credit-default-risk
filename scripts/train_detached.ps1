# Run `python -m src.train` as a detached process that keeps the PC awake while
# it runs (Windows SetThreadExecutionState; released automatically on exit).
# Output goes to reports/train_log.txt. Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\train_detached.ps1
Set-Location (Split-Path $PSScriptRoot -Parent)
Add-Type -Name Power -Namespace Win -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Win.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$env:PYTHONIOENCODING = "utf-8"
# cmd redirection writes plain UTF-8 (PowerShell 5.1's *> would write UTF-16)
cmd /c ".venv\Scripts\python.exe -m src.train > reports\train_log.txt 2>&1 & echo exit code: %ERRORLEVEL% >> reports\train_log.txt"
[Win.Power]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
