# Product safety

## Workspace and external effects

- Host publish promotes changes from a disposable workspace into the original working tree. It is not a Git commit or push. Run the publish verification gate on the complete diff before promoting, whichever tool produced the diff. Do not bypass the gate. If no gate is defined or it cannot run, do not promote. Ask for direction.
