# Create clean run folders and separate log folders.
#   D:\agent_runs\<tool>_<rep>\       -> what the agent sees: TASK.md + data\ only
#   D:\agent_runs_logs\<tool>_<rep>\  -> our records (run_info.txt, transcripts), never visible to the agent
# Usage: .\setup_runs.ps1            (claude_1..3, codex_1..3)
param([string]$RunRoot = 'D:/agent_runs', [string]$LogRoot = 'D:/agent_runs_logs', [int]$Reps = 3)
foreach ($t in 'claude','codex') { foreach ($i in 1..$Reps) {
    $d = Join-Path $RunRoot "${t}_$i"
    $l = Join-Path $LogRoot "${t}_$i"
    if (Test-Path $d) { Write-Host "skip $d (exists)" }
    else {
        New-Item -ItemType Directory $d -Force | Out-Null
        Copy-Item -Recurse (Join-Path $PSScriptRoot 'agent_task\*') $d
        Write-Host "created $d"
    }
    if (-not (Test-Path (Join-Path $l 'run_info.txt'))) {
        New-Item -ItemType Directory $l -Force | Out-Null
        @"
tool: $t
rep: $i
app_version:
model:
permission_mode:
python_env: D:\envs\nowcast\Scripts\python.exe (Python 3.11.8)
machine: laptop (timeout), Windows x64
date:
start:
end:
continue_replies: 0
manual_command_approvals: 0
transcript:
notes:
"@ | Out-File (Join-Path $l 'run_info.txt') -Encoding utf8
        Write-Host "created $l\run_info.txt"
    }
}}
