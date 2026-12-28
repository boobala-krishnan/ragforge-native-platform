# OpenCode Multi-Agent Definitions for the RAG Platform

This package contains suggested OpenCode subagent definitions for the RAG project.

## Contents

- `.opencode/agents/planner.md`
- `.opencode/agents/backend.md`
- `.opencode/agents/data-engineer.md`
- `.opencode/agents/ingestion.md`
- `.opencode/agents/rag-engineer.md`
- `.opencode/agents/eval-engineer.md`
- `.opencode/agents/qa.md`
- `.opencode/agents/security-reviewer.md`
- `.opencode/agents/reviewer.md`
- `.opencode/agents/docs.md`

## Installation

1. Extract this ZIP at the root of your RAG repository (or copy its `.opencode/agents/` directory there).
2. Keep the `AGENTS.md` project brief at the repository root.
3. Open the project in OpenCode and check which subagents your installed version/configuration supports.
4. Start with the orchestrator prompt below.

## Suggested OpenCode kickoff prompt

Read `AGENTS.md` and inspect the repository and available subagents. Act as the lead orchestrator. Create or update `WORKFLOW_STATE.md`, plan M0, define interfaces and file ownership, and delegate independent planning/review tasks. Implement one milestone at a time, integrate agent work, run the relevant tests, and report exact verified results. Do not claim tests passed unless you ran them. Begin with M0 and keep the repository runnable.

## Important

These definitions guide agent behavior; they do not guarantee that every role will be spawned automatically. Use the planner/orchestrator to delegate according to the tools and agent configuration available in your OpenCode setup.
