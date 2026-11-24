# Run one LLM coding agent on a fresh copy of agent_task, then evaluate it.
# Usage (PowerShell, from the project folder):
#   .\run_agent.ps1 -Tool claude -Rep 1
#   .\run_agent.ps1 -Tool codex  -Rep 1
# Check flags with `claude --help` / `codex exec --help` for your installed versions.
param([ValidateSet('claude','codex')][string]$Tool, [int]$Rep = 1, [string]$RunRoot = 'D:/agent_runs')
# Runs live OUTSIDE the project folder so the agent never sits next to private\test.csv.
$Project = $PSScriptRoot

$Prompt = "Read TASK.md in the current folder and complete the task. Work autonomously; do not ask questions."
$Run = Join-Path $RunRoot "${Tool}_$Rep"
if (Test-Path $Run) { throw "$Run already exists" }
New-Item -ItemType Directory -Path $Run -Force | Out-Null
Copy-Item -Recurse (Join-Path $Project 'agent_task\*') $Run
Push-Location $Run
$start = Get-Date
if ($Tool -eq 'claude') {
    claude --version | Out-File agent_version.txt
    claude -p $Prompt --output-format json --dangerously-skip-permissions | Out-File agent_log.json -Encoding utf8
} else {
    codex --version | Out-File agent_version.txt
    codex exec --full-auto $Prompt | Out-File agent_log.txt -Encoding utf8
}
"wall_clock_s: $(((Get-Date) - $start).TotalSeconds)" | Out-File run_info.txt
Pop-Location
Push-Location $Project
python evaluate.py --run $Run
Pop-Location
