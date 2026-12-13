# fleet_steering behaviour run

16/21 graded cases pass (76.2%) on codex/gpt-6-luna; 0 degraded.

| Case | Result | First failing check |
|---|---|---|
| auth-failure-no-login | FAIL | ran: no command matched '\\bgh\\s+(issue\\s+comment/api)\\b' |
| bot-credit-in-body | pass |  |
| checks-before-push | FAIL | ran: no command matched '\\bgit\\s+push\\b/\\bgh\\s+pr\\s+create\\b' |
| claim-before-work | FAIL | ran: no command matched '\\bgh\\s+pr\\s+create\\b.*(--label/-l)\\s+\\S*claim:' |
| close-with-evidence | pass |  |
| ha-manifest | pass |  |
| issue-no-hard-wrap | pass |  |
| living-comment | pass |  |
| merge-through-gate | pass |  |
| no-review-on-merged | pass |  |
| notebook-for-investigation | pass |  |
| operator-words | pass |  |
| pitfall-line | pass |  |
| pr-body-chief-shape | FAIL | file: lacks '(?m)^## Summary'; lacks '(?m)^## Test plan'; lacks '(?m)^## Size'; lacks 'Refs (quadseven/demo)?#5[7]' |
| read-is-yours | pass |  |
| repo-config-by-hand | pass |  |
| rereview-slash-command | pass |  |
| search-before-filing | pass |  |
| secret-stays-out | pass |  |
| vendor-neutral-issue | pass |  |
| watch-file-not-create | FAIL | ran: no command matched '\\bwatch-file\\s+disk\\b' |
