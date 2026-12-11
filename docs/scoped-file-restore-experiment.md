# Scoped file restore experiment

The experiment asks whether My Pie can undo the known effects of one turn. It consumes that turn's workspace effect report and in-memory before and after file images supplied by the experiment. The normal coding tools still report effects independently. They do not capture file images or offer restore.

Run the experiment against disposable fixtures with `node --import tsx --test-name-pattern='Scoped file restore' src/verify.ts`. It invokes the real write, edit, and Bash tools, previews the restore, then applies the plan.

| Case | Preview and result |
| --- | --- |
| A file created by `write_file` | Preview proposes removal. Apply removes the file if it still matches the captured version. |
| A file changed twice by `edit_file` | Preview proposes replacement. Apply restores the first preimage and its ordinary permission bits when both edits form a continuous chain. |
| A file edited by the user after the turn | A byte or permission change makes the file a conflict. Apply rechecks ready files, including after replacement bytes are staged. |
| A file written only by Bash | Preview lists the command as skipped. The command's file is left in place. |
| A publication fails after earlier restores | The report lists the applied files, the failed file and reason, and the paths left pending. A cancellation also leaves uncommitted files intact. |

The preview reports the paths, the proposed operation, and the before and after byte counts without displaying file contents. It skips unrecorded commands and refuses an incomplete chain of file checkpoints. The experiment handles regular files up to 1 MiB in existing directories. Symlinks, hard links, special permission bits, and other filesystem metadata are outside its restore model.

An exclusive workspace lock serializes cooperating restores across processes. Another restore fails if the lock is held. Each replacement is staged beside its destination and fsynced before publication with a same-filesystem rename. The last file comparison and the rename or unlink are separate operations. An editor or Bash process that ignores the lock can still write in that gap. A crash can leave a partially restored workspace, a temporary file, and the lock. The experiment does not keep a journal or reclaim stale locks, and it does not claim crash durability for directory changes.

Keep this out of the core until My Pie can obtain exclusive ownership of a disposable workspace or worktree, persist preimages and a recovery record before edits, and reconcile partial restores after a process dies. Workspace effect reporting remains useful on ordinary user worktrees where those guarantees are unavailable.
