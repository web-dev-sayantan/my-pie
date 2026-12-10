import { randomUUID } from "node:crypto";
import { closeSync, mkdirSync, openSync, realpathSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";

function isAlive(pid: number): boolean {
  if (!Number.isSafeInteger(pid) || pid < 1) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException).code !== "ESRCH";
  }
}

/** Claim ownership in the same SQLite file, even through a symlinked path. */
export function acquireDaemonLease(filename: string): { dbPath: string; release: () => void } {
  if (filename === ":memory:") throw new Error("The daemon requires a persistent SQLite database.");
  const absolute = path.resolve(filename);
  mkdirSync(path.dirname(absolute), { recursive: true, mode: 0o700 });
  closeSync(openSync(absolute, "a", 0o600));
  const dbPath = realpathSync(absolute);
  const token = randomUUID();
  const db = new DatabaseSync(dbPath);
  try {
    db.exec(`
      PRAGMA busy_timeout = 5000;
      CREATE TABLE IF NOT EXISTS local_daemon_owner (
        singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
        pid INTEGER NOT NULL,
        token TEXT NOT NULL
      );
      BEGIN IMMEDIATE;
    `);
    try {
      const row = db.prepare("SELECT pid FROM local_daemon_owner WHERE singleton = 1").get();
      if (row && isAlive(Number(row.pid))) {
        throw new Error(`A local daemon already owns this database (PID ${row.pid}).`);
      }
      db.prepare(`
        INSERT INTO local_daemon_owner (singleton, pid, token) VALUES (1, ?, ?)
        ON CONFLICT (singleton) DO UPDATE SET pid = excluded.pid, token = excluded.token
      `).run(process.pid, token);
      db.exec("COMMIT");
    } catch (err) {
      db.exec("ROLLBACK");
      throw err;
    }
  } catch (err) {
    db.close();
    throw err;
  }

  let released = false;
  return {
    dbPath,
    release: () => {
      if (released) return;
      db.prepare("DELETE FROM local_daemon_owner WHERE singleton = 1 AND token = ?").run(token);
      released = true;
      db.close();
    },
  };
}
