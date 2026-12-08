# EC Racing

### **Take-home Assignment Disclaimer**
* Author Name:Sean Brainard (LTU ID:000792986)
* Work Ownership: This work is my own. It is not a copy from someone (Yes/No):Yes 
* GenAI Assistance: Percentage of code generated with AI tools: 75%% (Used to generate simulation enviroment help with code and testing.)
* Understanding: I understand every part of this code (Yes/No): Yes 
* Confidence: I am confident that I can modify, adapt, and extend this code on my own (Yes/No):Yes




EC Racing compares methods for finding small neural network driving controllers. Eight controllers race in a top-down 2D
simulator. The cars have the top speed of a Formula 1 car and two to three times its grip (5 g at low speed, rising to
10 g at 250 km/h; at most 378 km/h; no engine power or drag model). Easy to Hard are generated circuits at Formula 1
size; Extra hard is 19 real training circuits, driven in both directions. Four held-out circuits (Melbourne, Sakhir,
Sepang and Silverstone) form the test, where each final controller's best flying lap is compared with the circuit's pole
lap (lap times are whole steps of 0.05 s, so a lap within 0.05 s of pole is not resolvable):

- **Imitation learning:** a hand-designed baseline and three Keras Tuner searches (random search, Hyperband,
  Bayesian optimization) are trained to imitate a scripted expert driver, refined by DAgger and then pushed for speed
  by an evolution strategy grown from each of them.
- **Neuroevolution:** a genetic algorithm grows its own networks from the inputs wired to the outputs (hidden
  units and layers, no size limit), an evolution strategy evolves the weights of a fixed network, and NEAT evolves nodes
  and connections.
- **Hybrid:** a seeded evolution strategy starts from the DAgger-refined baseline and continues by driving.

Every method trains until it masters the curriculum: on every map of a generation (generated, or real circuits drawn
from the 38 training layouts), at least 90% of its population must complete three laps within the target time, three
generations in a row, on each level from Easy to Extra hard, however long that takes (version 3.11 has no safety stop).
In the speed push that follows, the target time is shortened by 2% at a time whenever half of the population beats it
three generations in a row, until 1,000 generations pass without that. The run then hardens (version 3.15): at its
last mastered target, which no longer tightens, it trains until 90% of the population finishes every map within it,
three generations in a row, and its final controller must finish all 20 validation maps. Every method is trained
four times: run 0 is seeded (seed 0) and replays exactly, runs 1 to 3 set no seed, so their random choices differ
every time; results are reported for each run and their mean. Every evolved car also evolves its own setup next to
its network: the length of its distance sensors (30–1,000 m, 150 m at the start) and its steering sensitivity (⅓–3),
judged only by success and lap time.

Every car chooses one of 45 actions: nine steering levels in steps of 0.25 (full lock left to full lock right) and five
throttle levels (full and half brake, coast, half and full gas), so a network has 45 outputs (spec §6).

**Stall boost:** after 100 speed-push generations without a mastered target, the decision layer (the output layer's
weights and biases; NEAT's connections into output nodes) mutates three times as hard, and the steering sensitivity
mutates with probability 0.5 and standard deviation 0.2, until the next target is mastered; the speed push ends after
1,000 such generations (spec §9.4). The boost only scales random draws that are made anyway, so run 0 still replays
exactly. `python scripts/boost_pilot.py boost` and `python scripts/boost_pilot.py plain` compare the speed push with
and without it (spec §12.2); the results are in `results/pilots/revision3.6/`.

Generated maps have a road width that changes along the lap, and the networks see their position across the road and the
road's width next to the nine distance rays and the speed, and six about the racing line (18 inputs), so that they drive
any width rather than the one they trained on. The evaluation adds a robustness table: the four test circuits rebuilt at
constant road widths of 6, 10, 14 and 18 m, the first narrower than any road met in training. The project report
is `docs/ec-racing-report.pdf`.

The evaluation also reports the pole-lap table and figure of the four test circuits (notebook 08).

**Data and licences:** the real circuits come from the racetrack database of the Technical University of Munich
(https://github.com/TUMFTM/racetrack-database), LGPL-3.0, vendored in `data/racetracks/` (see
`data/racetracks/SOURCE.md`). The files in `data/racetracks/racelines/` are the database's published racing lines of the
23 training and test circuits, copied unchanged; they are used only to check EC Racing's own racing line (spec §4.8).

## Setup on a Windows desktop (WSL 2)

The experiment runs on Linux. On Windows it runs in the Windows Subsystem for Linux.

1. **Install WSL 2 with Ubuntu.** In PowerShell as administrator: `wsl --install -d Ubuntu`, restart Windows, then
   open *Ubuntu* from the Start menu and create a Linux user when asked.
2. **Install Miniconda** in the Ubuntu terminal:

   ```bash
   cd ~
   wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
   bash Miniconda3-latest-Linux-x86_64.sh -b
   ~/miniconda3/bin/conda init bash
   exec bash
   ```

3. **Give WSL access to GitHub over SSH:**

   ```bash
   ssh-keygen -t ed25519 -C "ec-racing desktop"      # press Enter at each question
   cat ~/.ssh/id_ed25519.pub
   ```

   Copy the printed line into GitHub → Settings → SSH and GPG keys → New SSH key, then check it with
   `ssh -T git@github.com`.
4. **Clone the project into the Linux home folder** (not under `/mnt/c`: files on the Windows drive are much slower
   from WSL):

   ```bash
   cd ~
   git clone <repository SSH URL> ec-racing      # the URL under Code → SSH on the repository's GitHub page
   cd ec-racing
   git checkout build
   ```

5. **Create the Python environment:**

   ```bash
   conda create -y -n ec-racing python=3.13
   conda activate ec-racing
   pip install -r requirements.txt
   python -m pytest -q                               # the fast tests should all pass
   ```

   If `conda` asks to accept the terms of service of its default channels, run the command it prints and repeat
   `conda create`. Activate the environment (`conda activate ec-racing`) in every new terminal.
### Compiled simulator

Training runs its time trials on a compiled simulator (`racing/fastsim.cpp`, specification §5.7), which gives
exactly the numpy simulator's results at about a tenth of the processor time. It needs g++:

    sudo apt install build-essential

Without administrator rights, conda-forge's compiler works as well: `conda install -c conda-forge gxx` into the
environment. The `g++` beside the environment's Python is used first, then `g++` on the path; `EC_RACING_CXX` names
another compiler. `scripts/fleet.py setup` installs it on a server that has no g++.

The library is built into `racing/_fastsim-<id>.so` the first time a run needs it, where `<id>` identifies the
source, the compiler flags and the processor, so a `git pull` that changes `fastsim.cpp` leads to a new build. When
the library loads, it is checked against numpy on this machine (math functions and network outputs). Without g++, or
if the check finds a difference, a run prints one warning and uses the numpy simulator, with the same results.
`EC_RACING_SIM=numpy` forces numpy. The compiled simulator uses every logical processor available to the run;
runs side by side share them through the operating system at no cost (specification §3.2). `EC_RACING_THREADS=8`
fixes the number, to keep processors free for other work.

6. **Keep Windows awake and without restarts.** WSL pauses while Windows sleeps. Set Settings → System → Power →
   *Screen and sleep* → "When plugged in, put my device to sleep after" to *Never* (or run `powercfg /change
   standby-timeout-ac 0` in PowerShell) for the duration of the run. Pause Windows Update for the duration of the run
   as well (Settings → Windows Update → *Pause updates*): an update restart stops the run, which then has to be
   resumed by hand.
7. **Give WSL enough memory.** WSL 2 may use only about half of the machine's memory by default, and every worker
   process holds its own Python, NumPy and track cache (up to 8 built tracks, about 0.8 GB; a real circuit's road grid
   takes up to about 105 MB and is loaded from the cache, its distance map memory-mapped; see Several machines). To
   raise the limit, create `%UserProfile%\.wslconfig` in Windows with, for example,

   ```ini
   [wsl2]
   memory=24GB
   ```

   sized for the machine (leave a few GB for Windows), then run `wsl --shutdown` in PowerShell and open Ubuntu again
   to apply it. Check the memory with `free -h` during the first hour at Extra hard (notebook 03 reaches it first);
   if *available* falls below about 2 GB, stop the run, lower `EC_RACING_JOBS` and resume.
8. **Worker processes.** The compiled simulator needs no setting: it uses every processor. `EC_RACING_JOBS` (default
   6) is the number of worker processes of the numpy simulator, DAgger's driving, dataset collection and the final
   evaluation; each holds its own maps (step 7). `python -m racing.bench generation` times only the simulator in
   use; `EC_RACING_SIM=numpy python -m racing.bench generation` times numpy and ends with a line such as
   `export EC_RACING_JOBS=16`; add it to `~/.bashrc` to keep it.

To update the code later: `git pull`, but never while a run is in progress (see below).

## Setup on Linux

On a Linux machine follow steps 2–8 without WSL, and install g++ as described in the "Compiled simulator" subsection
after step 5. On the development laptop the Conda base environment is used instead of `ec-racing`, with
`~/miniconda3/bin/python` in place of `python`.

## Running the experiment

One command runs the eight notebooks in order and saves their outputs into the notebook files:

```bash
python scripts/run_notebooks.py
```

The run takes days rather than hours: every method trains until it masters the curriculum and can no longer get
faster. A live status line shows the current run, level, generation, the worst map's success share against 90%, the
streak and the elapsed time (during the imitation training of notebook 02: the epoch and validation accuracy, or the
Keras Tuner trial); level-ups, mastery goals, target reductions and finished runs are printed as permanent lines and
kept in `results/run_log.txt`. The notebooks run on the CPU, and what their kernels print themselves (TensorFlow and
library messages) goes to `results/kernel_log.txt` instead of the terminal.

Under WSL 2, Windows can stop the Linux distribution when no WSL terminal is open, which would end the run. Keep a
WSL terminal open for the whole run (it may be minimized). The recommended way is `tmux`, which also lets a terminal
window be replaced without stopping the run:

```bash
sudo apt install tmux                                # once
tmux new -s ec-racing                                # starts a session
conda activate ec-racing
python scripts/run_notebooks.py                      # runs in the foreground inside the session
```

Detach with Ctrl+b then d (the run continues), and reattach with `tmux attach -t ec-racing`. Alternatively, run it with
`nohup`, writing the console output to a log file; a WSL window must still stay open:

```bash
mkdir -p results
nohup python scripts/run_notebooks.py > results/run_console.txt 2>&1 &
```

From another terminal, watch the run with:

```bash
python -m racing.progress                            # live status; Ctrl+C stops watching only
```

- **Stopping and resuming:** stop with Ctrl+C, or from another terminal with `pkill -f scripts/run_notebooks.py`. The
  runner ends the notebook's kernel (and its worker processes), notes the stop in the run log and exits with code 130
  within a few seconds. Start the same command again to continue: finished runs are skipped and an interrupted run
  continues from its last checkpoint, losing at most one generation. A resumed run 0 produces exactly the same results
  as an uninterrupted one; a resumed run (1 to 3) continues from the state of its random generator saved in the
  checkpoint.
- **One runner at a time:** a second `run_notebooks.py` on the same `results/` stops at once with exit code 4 and
  names the process that holds `results/.runner.lock`.
- **After a crash or power loss:** if a result file was cut short, the runner lists it and exits with code 3. Delete
  only the files it lists and start again; the steps they belong to are redone. Do not use `--fresh` for this.
- **A stopped run:** when the status has not changed for ten minutes, the status line ends with
  "(no update for N min)": the run may have stopped, or be in a step without status updates such as the evaluation.
  Check whether the runner is still running (`tmux attach -t ec-racing`, or `ps`).
- **During the run:** do not `git pull` or edit the code (the runner records the commit of every start and warns
  when it changed), and do not use the viewer's training view, which competes for the processors and inflates the
  reported times.
- **From a notebook:** `python scripts/run_notebooks.py --from 04` starts at notebook 04.
- **Starting over:** `python scripts/run_notebooks.py --fresh` removes the earlier results (runs, controllers,
  dataset, tables, figures and run record; pilots, viewer runs and the archive are kept) and starts from notebook 01.
- **Keeping the earlier results:** `python scripts/run_notebooks.py --archive NAME` moves what `--fresh` would delete
  to `results/archive/NAME/` and exits without running anything; the next start begins afresh. It never overwrites an
  archive. The revision 3.1 results are archived as `revision3.1`.
- **Changed settings:** if the settings in `racing/config.py` differ from those recorded by earlier runs, the runner
  stops before running anything, names the differing settings and exits with code 3. Run again with `--fresh`, or
  archive the earlier results first with `--archive`.

| Notebook | Purpose |
|---|---|
| `01_dataset` | Expert dataset on the generated levels and the real layouts |
| `02_imitation` | Baseline, Keras Tuner searches, training of runs 0 to 3 |
| `03_dagger` | DAgger refinement and speed push of the four imitation methods, runs 0 to 3 each |
| `04_ga` | Genetic algorithm, runs 0 to 3 |
| `05_es` | Evolution strategy, runs 0 to 3 |
| `06_es_seeded` | Seeded evolution strategy, runs 0 to 3 |
| `07_neat` | NEAT, runs 0 to 3 |
| `08_evaluate` | Tables and figures |

The processor, worker count and thread setting, package versions, settings, code version (git commit) and notebook times are recorded
in `results/run_info.json`. Each evolutionary run's `summary.json` also records the machine it finished on (host,
processor, worker count, thread setting), because runs may be trained side by side or on several machines (below). Their training
times then depend on the machine and on what else ran on it, so compare the methods' cost by evaluations
(`evals`, exact on any machine) and give training times as context.

Results are written to `results/`, which is not under version control:

| Path | Contents |
|---|---|
| `results/dataset.npz`, `results/dataset_info.json` | Expert dataset and its collection time |
| `results/runs/<method>/seed<k>/` | Evolutionary runs: `log.csv` (one row per generation), `checkpoint.pkl`, `summary.json` |
| `results/runs/<method>/seed<k>/` (imitation methods) | `imitation.keras`, `dagger.keras`, the DAgger rows, state and summary, and `speed/` for the speed push |
| `results/runs/<method>/search/` | Keras Tuner search: trials, summary and exported models |
| `results/champions/<method>/seed<k>.keras` | Final controllers (evolved dense networks also as `.npy`; NEAT genomes as `.json`) |
| `results/champions/best_seeds.json` | Each method's better run on the validation maps, named in the report's tables |
| `results/tables/`, `results/figures/` | Results tables (CSV and Markdown) and figures, including the network figure |
| `results/status.json`, `results/run_info.json`, `results/run_log.txt`, `results/run_console.txt` | Live status, record, log and console output of the run |
| `results/status/`, `results/train_logs/` | Status file and output of each run trained side by side (`--runs`) |
| `results/machines/<name>/` | Run log and record of a server, copied by `scripts/fleet.py collect` |
| `results/pilots/revision3/`, `results/pilots/revision3.1/`, `results/pilots/revision3.2/`, `results/pilots/revision3.8/`, `results/pilots/revision3.9/`, `results/pilots/revision3.10/`, `results/pilots/revision3.11/`, `results/pilots/revision3.12/` | Pilot runs of revisions 3, 3.1 (with setup evolution), 3.2 (with road widths), 3.8 (Formula 1 car, real circuits), 3.9 (45 actions, speed push to 50%), 3.10 (racing line, 18 inputs), 3.11 (5-10 g grip) and 3.12 (NEAT weight replacement 0.002) |
| `results/circuit_grids/` | The real circuits' road grids, built once per machine (23 files, about 570 MB), kept between runs |
| `results/racing_lines/` | The real circuits' racing lines, one file per layout and code identity, built once per machine like the grids, kept between runs |
| `results/app_runs/<method>/seed<k>/`, `results/app_runs/champions/` | Training started in the viewer, and the best car of each such run; never part of the reported results |
| `results/archive/revision2-notebooks/` | The notebooks of the revision 2.0 run, with their outputs |
| `results/archive/revision3.1/` | The revision 3.1 results (runs, controllers, dataset, run record), shown by the viewer's **Results folder** control |

To copy results to Windows, open `\\wsl$\Ubuntu\home\<Linux user>\ec-racing\results` in File Explorer.

### Several machines

A compiled run uses every processor and runs side by side share them, so several jobs side by side keep a machine busy
through each run's map building and Keras phases, and several machines can share the experiment. The runs are
independent: run 0's results depend only on its seed and the settings, so where it trains changes only its training
time, while runs 1 to 3 also depend on chance. Keras jobs come first: they train with 4 TensorFlow threads, and an
evolution phase runs at the lowest priority (nice 19), using whatever processors the searches and DAgger refinements
leave (specification §3.2).

**Side by side on one machine:**
`python scripts/run_notebooks.py --runs nb:01,search:kt_random,baseline:0,ga:1 --at-once 8` runs these jobs: runs of
any method, trained directly (`python -m racing.train <approach> <seed>`, the same calls as their notebooks), the
Keras Tuner searches (`search:kt_random`, `search:kt_hyperband`, `search:kt_bayesian`;
`python -m racing.train search <method>`) and notebook 01 (`nb:01`), executed with its outputs saved. Each job has its
own status line and output log in `results/train_logs/`, and starts, in the order listed, as soon as a slot is free and
its inputs exist:

| Job | Waits for |
|---|---|
| `nb:01` (dataset), `ga:k`, `es:k`, `neat:k` | nothing |
| `search:kt_random`, `search:kt_hyperband`, `search:kt_bayesian` | the dataset (notebook 01) |
| `baseline:k` (imitation network, DAgger, speed push) | the dataset |
| `kt_random:k`, `kt_hyperband:k`, `kt_bayesian:k` (retraining, DAgger, speed push) | the method's search |
| `es_seeded:k` | the refined Baseline of seed k (its DAgger run) |

A waiting job holds no slot. A job whose input nothing in the list makes is refused before anything starts; if a job
fails, the jobs waiting for it are reported and the others go on. Ctrl+C stops the running jobs and lists the ones not
started; the same command continues them. Afterwards, `python scripts/run_notebooks.py --from 02` finds the networks,
searches and runs complete and only reports them.

**On several machines:** `scripts/fleet.py` starts, watches, stops and collects runs on the desktop and on servers
reached from it, following `scripts/fleet.toml` (which machine runs which jobs, how many at a time, with how many
workers each). The plan follows measured generation times and memory (its comments show the arithmetic) and runs
every job at once: the desktop the dataset, the three searches, the 16 imitation runs and the 4 seeded ES runs, about
7.8 h; the server every GA, ES and NEAT run (12 runs), about 7 h (these times assume the patience of 600 generations of
version 3.8; version 3.9's patience of 1,000 lets a stall-free run's speed push last up to 400 generations longer, not
yet measured, and each stall the boost breaks restarts it, so a run can take longer). It runs on the desktop, in its Ubuntu shell with the
`ec-racing` environment active. A server is reached with Windows' `ssh.exe`, which goes through the school VPN
(GlobalProtect); WSL's own `ssh` does not.

Once, connect GlobalProtect and give the server Windows' SSH key, so that fleet.py can log in without a password:

```bash
ssh-keygen.exe -t ed25519                            # press Enter three times
cat "/mnt/c/Users/<Windows user>/.ssh/id_ed25519.pub" | ssh.exe <user>@<server> "mkdir -p ~/.ssh; chmod 700 ~/.ssh; cat >> ~/.ssh/authorized_keys; chmod 600 ~/.ssh/authorized_keys"
ssh.exe -o BatchMode=yes <user>@<server> hostname    # prints the server's name, without a password
```

Then, with GlobalProtect connected:

```bash
python scripts/fleet.py setup      # the server gets this commit's code, Python 3.13 with the pinned packages, and the
                                   # inputs its jobs need from the desktop, if any (again after every code change)
python scripts/fleet.py start      # every machine starts its runs in a detached tmux session named "fleet"
python scripts/fleet.py status     # one line per run in training on every machine, and the latest milestones
python scripts/fleet.py stop       # Ctrl+C in every session; the next start continues where the runs stopped
python scripts/fleet.py end        # end request: every run ends before its next generation with its final controller
python scripts/fleet.py collect    # copies the servers' finished runs here (any time; finished runs only)
python scripts/fleet.py archive revision3.1   # every machine moves its earlier results to results/archive/revision3.1/
python scripts/fleet.py finish     # once all 32 runs have finished: collect, then notebooks 02 to 08 here
```

**Version 3.8** changes every setting that affects results, so every result of version 3.7 and earlier is refused by
`run_notebooks.py --check` and is set aside before the new run:

```bash
python scripts/fleet.py stop
python scripts/fleet.py setup
python scripts/fleet.py archive revision3.6
# on each machine, before start: measure the peak memory of one evolution job and one Keras job, e.g. the 3.8 pilots
# (scripts/pilots.py) plus one final selection (the largest peak), each under `/usr/bin/time -v` ("Maximum resident
# set size"), then set that machine's at_once in scripts/fleet.toml from them
python scripts/fleet.py start
```

Each machine builds the real circuits' road grids once, in `results/circuit_grids/` (46 files for 23 grids, about
570 MB, kept between runs; grids of older code are removed after a day). Memory measured in version 3.8, peak of one
process: building one real circuit's grid peaks near 1 GB (Monza 976 MB, about 1 s); one generation's three maps
0.34 GB at Easy, 0.39 GB at Medium and 0.69 GB at Hard; the final selection, which holds all 20 validation maps at
once, about 2.4 GB; building one validation map or a robustness-width map peaks at 1.2–1.4 GB.
The `at_once` bounds in `scripts/fleet.toml` were set for version 3.8 from the pilots (desktop 20 jobs at once, server
12); version 3.9 changes only the output layers, so they hold.

**Version 3.9** changes the actions (45 instead of 15) and the speed push (50%, patience 1,000), so every result of
version 3.8 is refused by `run_notebooks.py --check` and is set aside before the new run; the pole check of the 3.8
controllers stays with it:

```bash
python scripts/fleet.py stop
python scripts/fleet.py setup
python scripts/fleet.py archive revision3.8
python scripts/fleet.py start
```

**Version 3.10** gives every track a racing line (the minimum-curvature line within the road, `racing/racing_line.py`),
gives the cars six inputs about it (18 in all), has the expert drive the line with a 200 m speed profile at the grip
share measured once (0.79, below), steering by the line's curvature, and picks each run's final controller
as the fastest car that succeeds on at least 18 of the 20 validation maps. Every result of version 3.9 is refused by
`run_notebooks.py --check` and is set aside before the new run; the pole checks of the 3.9 populations stay with it.
The expert's grip share is measured once with `python scripts/expert_grip.py` (it prints the value for
`EXPERT_GRIP_MARGIN`); the pilots write to `results/pilots/revision3.10/`. Real circuits' racing lines are computed once
per machine into `results/racing_lines/`. This version's edits to `racing/track.py` and `racing/circuits.py` change the
grid identity, so every machine rebuilds its 46 circuit grids (about 570 MB on disk, about 1 GB peak memory each) and
its 46 racing lines on first use. Skip the `archive revision3.9` command where that archive already exists (it refuses).

```bash
python scripts/fleet.py stop
python scripts/fleet.py setup
python scripts/fleet.py archive revision3.9
python scripts/fleet.py start
```

**Version 3.11** raises the grip to 5 g at low speed, rising to 10 g at 250 km/h (1.8 g and 5 g before); throttle and
brake are shares of the same grip, so the cars also launch and brake harder. The expert's steering is tuned again for
it (preview 0.05 s, gains 8 and 8, lookahead 6 m + 0.2 s × v) and its grip share measured again (0.80). Each run's
final controller is the fastest car that finishes at least 18 of the 20 validation maps within the time limit; if no
car finishes that often, the car with the most finishes, then the highest validation fitness (the best run of each
method likewise). The populations double (GA 2,000, ES 1,100 with 100 parents, NEAT 2,000), so a generation takes
about twice as long, and the safety stop is off: a run climbs the levels until it masters Extra hard, however long that
takes. Every result of version 3.10 is refused by `run_notebooks.py --check` and is set aside before the new run; the
pilots write to `results/pilots/revision3.11/`. The racing lines and circuit grids stay valid.

```bash
python scripts/fleet.py stop
python scripts/fleet.py setup
python scripts/fleet.py archive revision3.10
python scripts/fleet.py start
```

**Version 3.13** adds an end request. With the safety stop off, a run ends only when its speed push stalls, so
`fleet.py stop` keeps the runs resumable but gives no final controllers. `fleet.py end` writes `results/end_runs` on
every machine: each run ends before its next generation, selects its final controller as at any other end, and records
the outcome "time_limit" ("ended by time" in the training-cost table). Once every run has its summary, `finish`
reports them, lap times against the pole laps included. `start` removes the file. No setting changes, so the runs
continue from their checkpoints:

```bash
python scripts/fleet.py stop
python scripts/fleet.py setup
python scripts/fleet.py start
python scripts/fleet.py end        # at the time the runs should end
python scripts/fleet.py finish     # once every run has ended (it says which have not)
```

**Version 3.14** compares each test circuit with the fastest pole lap set on the database's layout instead of the last
season's: Lewis Hamilton's laps of 2020 at Sakhir (1:27.264) and Silverstone (1:24.303). Melbourne keeps its 2019 lap,
the last before the circuit was rebuilt for 2022, and Sepang its 2017 lap. Nothing trains again; on the machine that
holds every run, the evaluation runs again:

```bash
python scripts/run_notebooks.py --from 08
```

**Version 3.16** brings the specification up to date with the viewer (the leader's speed in mph, the pole-lap car and
the live network window with its training timeline) and repairs the head-to-head table: it now compares each
method's best run on the test circuits they all finished, because runs that finished none (ES run 0 and Baseline
run 3 of version 3.14) left the old table without lap times. Nothing trains again; the table gets its lap times at the next
evaluation.

**Version 3.18** moves the viewer into the web browser as a 3D view (see Viewer) and draws the results charts in a
cleaner style: a white background, runs told apart by shades of the method's color, and a faint line for every
generation under a bold 25-generation average. Nothing trains again and no notebook needs to run; on the machine that
holds the results, redraw the figures in `results/figures/` from the saved logs and tables (the networks figure keeps
its look):

```bash
python scripts/redraw_figures.py
```

**Version 3.15** adds hardening and a stricter final pick. In the version 3.14 results the final controllers finished
109 of 128 test races, and only 1 of the 32 finished all 20 validation maps. After its speed push a run now hardens at
its last mastered target until 90% of the population finishes every map within it, three generations in a row (the
rule of the levels; no stall boost, no 1,000-generation limit), and the final controller is the fastest kept car that
finishes all 20 validation maps (`FINAL_MIN_SUCCESSES` 20, 18 to version 3.14). The setting is recorded but no longer
compared, so every checkpoint stays valid: a run that ended under version 3.14 resumes into hardening, keeping its old
summary as `summary_before_hardening.json`; a run still on a level continues its levels, and mastering Extra hard ends
its hardening. An end request ends hardening too. The training-cost table shows "hardened · gen N". On the desktop, keep the version
3.14 results first: move its copies of the server's runs, then copy the rest (the checkpoints stay in place):

```bash
python scripts/fleet.py stop
python scripts/fleet.py setup
python scripts/run_notebooks.py --archive revision3.14 --runs ga:0,ga:1,ga:2,ga:3,es:0,es:1,es:2,es:3,neat:0,neat:1,neat:2,neat:3
rsync -a --exclude checkpoint.pkl results/runs results/champions results/tables results/figures results/machines \
      results/run_info.json results/run_log.txt results/archive/revision3.14/
python scripts/fleet.py start
python scripts/fleet.py end        # at the time the runs should end
python scripts/fleet.py finish     # once every run has ended (it says which have not)
```

**Version 3.12** lowers NEAT's weight replacement from 0.05 to 0.002 per weight and bias. A NEAT genome starts with
810 connections, so 0.05 replaced about 41 weights of every child with random values, and in the version 3.11 run half
of the children of cars that finished did not; 0.002 replaces about 1.6. NEAT's settings move to NEAT's own settings
record, as GA's own settings did in version 3.7, so the runs of the other methods made with 3.11 stay valid (a record
of 3.11 still lists NEAT's settings; they are ignored outside NEAT runs). Only the NEAT runs are trained again; the
pilots write to `results/pilots/revision3.12/`:

```bash
python scripts/fleet.py stop
python scripts/fleet.py setup
python scripts/fleet.py archive revision3.11-neat --runs neat:0,neat:1,neat:2,neat:3
python scripts/fleet.py start
```

Version 3.7 trained only the GA again; the runs of the other methods made with 3.6 stay valid:

```bash
python scripts/fleet.py stop
python scripts/fleet.py setup
python scripts/fleet.py archive revision3.6-ga --runs ga:0,ga:1,ga:2,ga:3
python scripts/fleet.py start
```

The runners stop first, so that no job of 3.6 starts with the code of 3.7. The unfinished ES, NEAT and imitation runs
continue from their checkpoints at the next start, while the GA runs of 3.6 are set aside and trained again. The race
view's "best" run per method (`results/champions/best_seeds.json`) is renewed when notebook 08 runs after the GA runs
have finished (`fleet.py finish`).

- `start` checks every machine first and starts nothing unless all are ready: the server has this commit (commit
  code changes first; a server gets the last commit), its environment and inputs, no machine holds earlier results
  made with other settings (keep those aside with `fleet.py archive NAME`, or only some runs with
  `fleet.py archive NAME --runs ga:0,ga:1`), and no runner is still training on any
  machine. Stop a runner started by hand first (Ctrl+C in its tmux session).
- The runs keep going when GlobalProtect or SSH disconnects; only fleet.py's commands need the connection. On the
  desktop, keep WSL running as for any run (see above).
- Run fleet.py in a terminal that stays open until the command ends, never with `nohup` or `setsid`: Windows programs
  that WSL starts (`ssh.exe`) end with the WSL session that started them. `setup` installs the server's environment
  detached on the server, so a dropped connection cannot stop the install; it follows the install's log
  (`~/ec-racing/.fleet/setup.log` on the server) and can simply be run again, which continues a running install
  rather than starting a second one. SSH notices a dead connection within about a minute.
- fleet.py opens few SSH connections per command (`setup` three, `start` two, `status` one, `collect` two) and, as
  a precaution against servers that block addresses connecting too often, at most four per 30 seconds.
- If a command says the server did not answer, check that GlobalProtect is still connected: its tunnel can stop
  passing traffic while the tray icon still shows it as connected; reconnect it and run the command again.
- `ssh.exe` misbehaves when WSL passes it input or output (it does not exit, and it stalls on larger input), so
  fleet.py runs it from a batch file in `C:\Users\Public\ec-racing-fleet` with Windows' own redirection, passes
  scripts in the command line and copies files with `scp.exe`.
- `collect` never replaces a run: a run that is already here in another version, an unfinished copy of it, or a run
  made with other settings is reported and left alone.
- Watch a session directly with `tmux attach -t fleet` (on a server, after `ssh.exe <user>@<server>`); detach with
  Ctrl+b then d. After the runner ends, the window stays open and shows its exit code.

## Pilots and benchmarks

```bash
python scripts/pilots.py ga es neat       # short runs from Easy: is the 90% requirement reachable?
python -m racing.bench generation         # generation time per thread or worker count
python -m racing.bench keras              # Keras epoch time per steps_per_execution and jit_compile (XLA stays
                                          # off: on the desktop it failed after ~130 Keras Tuner trials)
```

The pilots write to `results/pilots/revision3.12/` (each pilot deletes only its own folder there, so the earlier pilots
stay) and are not part of the reported results; their summary includes the populations' final mean sensor length and
steering sensitivity and the last speed-push target (`target_reduction`, percent shorter). Before notebook 03 has run, leave out the seeded
pilot: it needs a refined baseline of this revision.

## Viewer

```bash
python -m racing.app
```

The viewer is a page in the web browser, served by this Python process on the machine's own address. It prints a
banner and opens the page:

```
EC Racing viewer
  open:     http://127.0.0.1:8765/
  results:  /home/<Linux user>/ec-racing/results
  log:      /home/<Linux user>/ec-racing/results/viewer.log
  quit:     Ctrl+C here, or the Quit button
```

- **Starting:** if port 8765 is taken, the next free one is used, and the banner shows which; `--port N` starts the
  search at N, and `--no-browser` only prints the address, to be opened by hand. The page opens on the training view
  replaying the GA's notebook run 0 (its newest saved generation), so cars drive as soon as it appears; without that
  run it opens on App training, waiting for Play. The page needs a browser with WebGL
  (it says so if WebGL is missing) and no internet connection: three.js is part of the repository
  (`racing/web/vendor/`).
- **On the Windows desktop:** run the command in the Ubuntu terminal. Under WSL the viewer opens the page in the
  default Windows browser (with `cmd.exe /c start`); if no page opens, copy the banner's address into the Windows
  browser. The network window (below) is a separate window and is shown through WSLg.
- **Log:** `results/viewer.log` records the start, the address, every command the page sends, status changes, track
  loads, pages connecting and disconnecting, and errors. Look there first when the page does not respond.
- **One viewer, any number of pages:** reloading the page, or opening the address in a second tab, shows the same
  viewer; only the camera and the ray choice belong to each page. While no page is open, races and replays hold
  where they are, and training started in the viewer waits at its next generation until a page is open again.
- **Quitting:** the **Quit** button at the top right, or Ctrl+C in the terminal, ends the viewer, stops its training
  and closes the network window. Closing the browser tab does not end it.
- **Screen:** the panel with the view's statistics is at the top left. The top bar at the top right holds **Training |
  Race**, the cameras, the playback speeds (1×, 2×, 4×, 8×; 1× is twice real time) and **Play/Pause**, in the training
  view **All | Best | Worst**, the rays, the **Training setup** or **Race setup** button and **Quit**. The setup drawer
  opens under the top bar with the view's settings; its last line is the status line, which says what the viewer is
  doing or why something cannot be shown. A mini-map of the whole track is at the bottom right. F11 (the browser's
  full screen) fills the display.
- **Cameras:** **Chase** (behind the followed car), **Wheels** (beside its front wheel), **Top** (high above it; the
  default) and **Whole map** (the whole track, every car as a disc, no mini-map). Drag to turn the camera around the
  car, scroll to zoom, double-click to reset. The followed car is the best car shown in the training view, and the
  race leader or the car you chose in the race view.
- **Keys:** C cycles the cameras, R the rays, Escape closes the setup drawer. Training view: Space plays or pauses.
  Race view: ← and → change the track, Space starts or stops the race.
- **Training view:** in **Training setup**, choose an approach, run (*0 (seeded)* to *3*), difficulty and population
  size, then press Play (or Space). Training follows the mastery rules and continues until Stop, which freezes the
  cars where they are. Training runs in step with the replay: each generation is replayed once, then the next one
  trains, so the generation on screen is the one just trained. The playback speed sets the pace; the top bar's Play/Pause
  starts training or freezes both, and choosing a speed while paused continues. In the race view training runs at full speed. The panel shows the
  generation, the map, the difficulty, each map's success share against the requirement (90%, or 50% in the speed
  push), the streak, the target cut, the step size (mutation strength or σ), the cars kept, the best and mean
  fitness, the population's mean sensor length and steering sensitivity, and the best shown car's speed in mph. The
  progress card at the bottom left plots the lowest map success share per generation against the dashed requirement,
  with tall ticks for a level cleared and short ticks for a target cut or hardening.
- **Cars shown:** **All**, **Best** or **Worst** (top bar or drawer), and how many with the **Cars shown** slider in
  the drawer, from 1 to the population size. The best car shown is drawn in full with a white ring and its rays, and
  the camera follows it; the others are light see-through cars, so even 2,000 stay smooth.
- **Saved viewer training:** training started here is kept in `results/app_runs/<method>/seed<k>/`, separate from the
  reported results. For GA, ES, seeded ES and NEAT, Play continues the saved run of the selected method and run where
  it stopped (difficulty and population size apply only to a new run); **New run** deletes it and starts over. If a
  saved run cannot be resumed (other settings after a code update, or a damaged file), the panel says so: press New
  run. Baseline and Keras Tuner training always start afresh.
- **Watching a notebook run:** **Source: Notebook run** in Training setup replays the latest generation of the
  reported run of the selected method and run (`scripts/run_notebooks.py`), with the same panel, progress card and
  All | Best | Worst choice, so you can watch the whole population or just the best car (Best, 1 car). When a replay
  ends, the newest generation is loaded, so a run in progress is followed live; the view only reads the run, never
  slows it down or writes to it. For Baseline and Keras Tuner it shows the speed push. Runs started before this
  feature have no replay file; race their cars instead.
- **Earlier revisions' runs:** the **Results folder** control (in both setup drawers) switches between the current
  results and each archive in `results/archive/` (for example `revision3.1`). An archived run is replayed, and its
  controllers race, on its own revision's maps (revision 3.1: one road width per level, 16, 14, 12 and 10 m, read from
  the archive's `run_info.json`), and its networks read only the inputs they were trained with (revision 3.1: the nine
  rays and the speed). Every run of an archive was seeded: the Run control reaches each of its runs (an earlier
  revision may also hold run 2), and its cars are named by their seeds (*GA s0*, *GA s1*, …) and carry no stripe. A
  run whose networks do not match the selected folder is named in the status line instead. Training started in the
  viewer always uses the current results.
- **Race view:** in **Race setup**, pick a test map with the arrow keys or the track buttons, and a difficulty; the map
  is shown with the cars on the start line. **Who races** chooses the runs: *Best runs* (each method's best run; the
  default), *All runs* (every saved run of every method, up to 32 cars), *Seeded* (run 0 of every method) or
  *Unseeded* (runs 1 to 3), and each method's chip switches that method on or off; both are kept while the viewer is
  open. All runs of a method drive in its color; runs 1 to 3 carry a white stripe from the nose to the rear wing, and
  the leaderboard names run 0 *GA (seeded)* and runs 1 to 3 *GA r1* to *GA r3*. Press Start race, the top bar's Play or
  Space; Stop (or Space) returns to the start line, and the top bar's Pause holds a running race. When app cars exist, **Controllers** switches the
  list to the **app cars**: the best car of each viewer training run (saved after every generation, or whenever an
  imitation network improves), labelled for example *GA (app) s1*. App cars start switched off, race next to the
  reported controllers when switched on (drawn with white wings), and are never part of the reported results.
- **Race panel:** the followed car's speed in mph, its lap, its chosen action (for example *L½ gas*), its sensor length
  and its nearest road edge, then the leaderboard: position, car, laps, last and best lap, the gap to the pole lap on a
  test circuit, and the status. Rows that do not fit are counted as "… N more". The race leader (the car furthest
  along that is still racing) is followed; click a row to follow that car with the camera, the panel and the network
  window, and **Follow leader** to go back.
- **Grip:** *Normal* (a(v), 5 g rising to 10 g, the training grip) or *Unlimited* (10 × a(v)) sets the grip of the
  cars you watch in both views. It never affects training or results.
- **Sensor rays:** the top bar's rays control shows the followed car's nine rays as a red fan, each ray drawn to that
  car's own sensor length and glowing where it meets the road edge, or none; in the race view also every car's rays
  (R cycles).
- **Network window:** the **Network window** switch in either setup drawer opens a separate window (movable to another
  monitor, resizable, closed with the viewer) that shows a car's neural network live, about ten times a second: the
  inputs in real units (m, km/h, corner radius), every hidden layer as a column ("layer 1 · 16 neurons"), units shaded
  by activation (blue positive, orange negative), the 45 actions in nine steering groups with the chosen one named,
  and the strongest signals as curves. Full (the default) also draws every other connection faintly; Simple leaves
  them out (button or V). In the race view it shows the followed car, on the start line before the start. In the
  training view a timeline under the diagram collects the best network of every generation seen while the viewer is
  open: Play (Space) steps through them, ◀ ▶ (arrow keys) or a click on the timeline picks one, whose best car then
  drives the current map in the window, and Live (L) returns to the newest.
- **Difficulty:** Easy (gentle loops), Medium (circuits), Hard (circuits with a main straight into a hairpin,
  sometimes a chicane or esses), Extra hard (the 19 real training circuits, in both directions, with their real
  widths; the test circuits are the four held-out ones). Generated maps run clockwise or counter-clockwise and the
  panel's Map row names the road width.
- **Controllers of earlier revisions** have 10 or 12 inputs instead of 18 (or 15 actions instead of 45); the race view
  leaves them out and says so.
- **Racing line:** both views draw the racing line as a thin green ribbon on the road.
- **Pole lap's car:** on a test circuit, the pole lap's driver races as a see-through dark car, named for example
  *Lewis Hamilton 2020 (pole)*, with its own leaderboard row. It starts at speed on the start line and laps the racing
  line in exactly the pole time, its speed along the lap the car's ideal speed profile scaled to that time: only its
  lap time is real, where the driver was within a lap is an estimate. The cars never sense it.

## Tests

```bash
python -m pytest              # fast tests
python -m pytest -m slow      # slow tests: generator acceptance, Keras Tuner, runner, end-to-end
```
