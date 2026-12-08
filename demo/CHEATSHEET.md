# Tomorrow 12:00 PM — Presenter Cheat Sheet (30-Min Teams Talk)

**Setup:** `my-pie` + `oMLX` (`http://127.0.0.1:8000/v1`) + `Qwen3.6-35B-A3B` ($0.00, 100% on-device)  
**Audience:** Mixed (non-technical + engineers) · **Format:** Online Microsoft Teams screen share

---

## 11:45 AM Pre-Flight Checklist (15 Minutes Before Go-Time)

1. **Close memory hogs** (extra browser tabs, Slack, Docker) so `Qwen3.6-35B-A3B` runs at max tok/s while Teams shares video.
2. **Start & pre-warm `oMLX`** on `http://127.0.0.1:8000/v1` with `Qwen3.6-35B-A3B`.
3. **Verify `.env`** has:
   ```env
   PROVIDER=omlx
   MODEL=Qwen3.6-35B-A3B
   OMLX_BASE_URL=http://127.0.0.1:8000/v1
   ```
4. **Reset the sandbox & seed the save states** (takes 2 seconds):
   ```bash
   pnpm demo:reset && pnpm demo:seed
   node demo/sandbox-app/check.mjs   # Confirm this FAILS before the talk!
   ```
5. **Open 3 clean windows** (bump terminal font to **18–20pt** for Teams compression!):
   - **Browser Tab 1:** `open demo/slides.html` (press `F` for fullscreen, `S` for speaker notes if on a 2nd monitor).
   - **Browser Tab 2:** `open demo/sandbox-app/index.html` (TabSplit app, side-by-side with terminal).
   - **Terminal (split 2 panes):**
     - **Left pane:** `my-pie` + X-Ray commands
     - **Right pane:** `oMLX` live server logs showing `127.0.0.1:8000` requests & tok/s!
6. **Pre-warm the model once** with a quick 1-word prompt so weights are hot in unified memory before 12:00 PM.

---

## 30-Minute Run of Show

### 00:00 – 02:30 · Hook (Slides 1–2)
- Open strong: *"I'm on Teams so I can't flip Airplane Mode without dropping you all — instead, keep your eye on `127.0.0.1:8000` on my screen. Every token is running right here on my Mac for $0.00."*

### 02:30 – 08:00 · Act I: The Magic Trick (Slide 3 + Live Demo)
1. Show **TabSplit** in the browser:
   - Click **20% Tip** → total **shrinks** from `$20.00` to `$16.00` (crowd laugh!).
   - Click **Evening Mode** → nothing happens.
2. Launch `my-pie` in the left pane:
   ```bash
   pnpm start -- --cwd demo/sandbox-app --db demo/demo.db
   ```
3. **Copy-paste this exact prompt:**
   > `Users reported two bugs in TabSplit: picking a tip makes the total go down instead of up, and the Evening Mode button does nothing. Find both bugs, fix them, and run node check.mjs to verify.`
4. Point to the **right pane (`oMLX`)** streaming local requests on `127.0.0.1:8000`.
5. Once `check.mjs` prints `PASS`, **refresh the browser** → click **20% Tip** (`$24.00`!) and **Evening Mode** (flips to rich dark espresso!).
6. *(Optional 60s crowd pleaser)* Ask the chat: *"Pick a cafe name or item to add to the menu!"* → tell `my-pie` to add it → refresh browser!

### 08:00 – 14:30 · Act II, Reveal #1: Brain in a Jar + Glass-Box X-Ray (Slides 4–6)
1. Walk through Slides 4–6 (*"An AI is a brain in a jar. The entire agent is one `while` loop."*).
2. Reset the sandbox or run X-Ray in step-by-step mode:
   ```bash
   pnpm demo:reset
   pnpm demo:xray -- --step
   ```
   *(Press `Enter` at each beat while narrating: Stateless Call #1 → Sticky note `stop_reason: "tool_use"` → Laptop executes `read_file` → Call #2 re-sending full history → `stop_reason: "end_turn"`.)*

### 14:30 – 16:30 · Act II, Reveal #2: Five Hands (Slide 7)
- Walk through the 5 core tools (`read_file`, `write_file`, `edit_file`, `grep`, `bash`) — explain why 5 clean hands beat 50 cluttered tools on local models.

### 16:30 – 20:30 · Act II, Reveal #3: Total Amnesia & Free Compaction (Slides 8–9)
1. Slide 8 (*"50 First Dates"* — re-sends transcript from page 1 every turn).
2. Slide 9 — click the interactive **Run /compact** & **Run /restore** buttons right on the slide.
3. Switch to terminal and open the **pre-seeded bloated session**:
   ```bash
   pnpm start -- --db demo/demo.db --resume demo_compact
   ```
4. Inside `my-pie`, type these 3 commands one by one:
   - `/context` *(shows ~83% full!)*
   - `/compact` *(drops instantly to ~14% with $0 and 0 LLM calls!)*
   - `/restore` *(instant undo back to ~83%!)*

### 20:30 – 22:30 · Act II, Reveal #4: Swappable Lightbulb & Local Save File (Slide 10)
- Explain that the harness owns the loop, tools, and local SQLite file — the model is just a swappable lightbulb.
- *(Optional quick flex if ahead on time)* Run `/sessions` to show both saved threads stored locally in `demo/demo.db`.

### 22:30 – 25:00 · Act III: The Whole Map & Takeaways (Slides 11–12)
- Flash Slide 11 (4 clean files, zero agent frameworks) and Slide 12 (3 habits everyone can use tomorrow).
- *(Optional 3-second engineer mic-drop)* Run `pnpm check` to show the green offline verification suite.

### 25:00 – 30:00 · Q&A

---

## Emergency Fallbacks (Zero Panic!)

| If this happens on stage… | Do this immediately |
| :--- | :--- |
| `oMLX` stalls during X-Ray | Run `pnpm demo:xray -- --mock --step` (exact same Glass-Box walkthrough, instant offline response). |
| Local model gets slow during Act I | Jump to pre-seeded completed run: `pnpm start -- --db demo/demo.db --resume demo_backup`. |
| You want to re-run Act I cleanly | Run `pnpm demo:reset` (restores the two bugs in <50ms). |
| `demo/demo.db` was modified in rehearsal | Run `pnpm demo:seed` (rebuilds fresh save states in 1 second). |
