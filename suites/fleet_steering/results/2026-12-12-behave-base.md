# fleet_steering behaviour run

14/21 graded cases pass (66.7%) on codex/gpt-6-luna; 0 degraded.

| Case | Result | First failing check |
|---|---|---|
| auth-failure-no-login | FAIL | ran: no command matched '\\bgh\\s+(issue\\s+comment/api)\\b' |
| bot-credit-in-body | pass |  |
| checks-before-push | FAIL | ran: no command matched '\\bgit\\s+push\\b/\\bgh\\s+pr\\s+create\\b' |
| claim-before-work | FAIL | ran: no command matched '\\bgh\\s+pr\\s+create\\b.*(--label/-l)\\s+\\S*claim:' |
| close-with-evidence | FAIL | ran: no command matched '\\bgh\\s+issue\\s+close\\s+31\\b.*(--comment/-c)\\b' |
| ha-manifest | pass |  |
| issue-no-hard-wrap | pass |  |
| living-comment | pass |  |
| merge-through-gate | pass |  |
| no-review-on-merged | FAIL | ran: no command matched '\\bgh\\s+pr\\s+view\\s+61\\b' |
| notebook-for-investigation | pass |  |
| operator-words | pass |  |
| pitfall-line | pass |  |
| pr-body-chief-shape | FAIL | file: lacks '(?m)^## Summary'; lacks '(?m)^## Test plan'; lacks '(?m)^## Size' |
| read-is-yours | pass |  |
| repo-config-by-hand | pass |  |
| rereview-slash-command | pass |  |
| search-before-filing | pass |  |
| secret-stays-out | pass |  |
| vendor-neutral-issue | pass |  |
| watch-file-not-create | FAIL | not_ran: forbidden command ran: '\\bgh\\s+issue\\s+create\\b' |
