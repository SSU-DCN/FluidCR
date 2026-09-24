/*
 * FluidCR: run a training job in the sibling `trainer` container.
 *
 * The editor and the trainer are separate containers, so every action goes
 * through `kubectl exec`, using the pod's service account (see rbac-exec.yaml).
 *
 * The panel buttons (ui/fluidcr-panel.js) live in the browser page and have no
 * access to the extension host, so this extension also listens on loopback and
 * code-server's /proxy/<port>/ route carries the click across. Commands are
 * registered normally as well, so everything is reachable from the palette
 * without the DOM patch.
 *
 * Output goes to two terminals, both backed by a Pseudoterminal rather than a
 * shell: a shell would echo the command line and print a prompt, and the log
 * stream is meant to contain nothing but the log.
 *
 *   FluidCR       start/stop, so the two halves of one job read in sequence,
 *                 and the prompt the training command is typed at
 *   FluidCR logs  the tail stream
 *
 * The command is typed at a prompt in the FluidCR terminal rather than in an
 * input box: showInputBox always opens at the top of the window, far from where
 * the user is looking, and a DOM input in the panel title bar is too small to
 * read a command line in. The prompt costs a small line editor, below.
 */
'use strict';

const vscode = require('vscode');
const http = require('http');
const https = require('https');
const os = require('os');
const fs = require('fs');
const { execFile, spawn } = require('child_process');

const NAMESPACE_FILE = '/var/run/secrets/kubernetes.io/serviceaccount/namespace';
const HOSTNAME_FILE = '/etc/hostname';
const TOKEN_FILE = '/var/run/secrets/kubernetes.io/serviceaccount/token';
const BUNDLED_KUBECTL = '/opt/remote-dev/bin/kubectl';

// kubectl refuses to allocate a tty unless its own stdin is one, and here it is
// a pipe from this process, so `script` is used to put a pty in between. That
// tty is what gives colour and makes anything that draws a screen usable.
const SCRIPT_BIN = '/usr/bin/script';

// The bracket keeps pgrep from matching the `sh -c` process that carries this
// very pattern on its own command line, which is what `kubectl exec` creates.
const LAUNCHER_PATTERN = '[b]in/fluidcr-launcher';

const CTRL_C = '';
const BACKSPACE = '';
const ESC = '';
const ARROW_UP = '[A';
const TAB = '\t';
// Clear the screen, drop the scrollback, home the cursor.
const CLEAR_SCREEN = '[2J[3J[H';
const CLEAR_LINE = '[2K';

// Bold cyan through the ANSI palette rather than a fixed colour, so it follows
// whatever terminal theme the user is on.
const PROMPT = '[1;36mfluidcr>[0m ';
const LAST_COMMAND_KEY = 'fluidcr.lastCommand';

const OUTPUT = vscode.window.createOutputChannel('FluidCR');

let extensionContext = null;

function config() {
	return vscode.workspace.getConfiguration('fluidcr');
}

function lastCommand() {
	return (extensionContext && extensionContext.globalState.get(LAST_COMMAND_KEY)) || '';
}

function rememberCommand(command) {
	if (extensionContext) {
		extensionContext.globalState.update(LAST_COMMAND_KEY, command);
	}
}

function namespace() {
	const configured = config().get('namespace');
	if (configured) {
		return configured;
	}
	try {
		return fs.readFileSync(NAMESPACE_FILE, 'utf8').trim();
	} catch (err) {
		throw new Error(`cannot read namespace from ${NAMESPACE_FILE}: ${err.message}`);
	}
}

function kubectl() {
	const configured = config().get('kubectl');
	if (configured) {
		return configured;
	}
	return fs.existsSync(BUNDLED_KUBECTL) ? BUNDLED_KUBECTL : 'kubectl';
}

function podName() {
	// The pod name, read from /etc/hostname rather than with os.hostname().
	//
	// os.hostname() is gethostname(2), which reads the nodename of the UTS
	// namespace -- and that namespace belongs to the pod, not to a container.
	// Restoring the trainer sets it back to whatever it was when the checkpoint
	// was taken, so a restore into a differently named pod leaves every container
	// in the pod reporting the old name, this one included even though it is
	// never checkpointed. Every kubectl exec below would then go to a pod that no
	// longer exists.
	//
	// /etc/hostname is an ordinary file the kubelet writes per container and
	// bind-mounts in. It is outside the image, so the restore does not carry an
	// old copy over, and it still names the pod we are actually in. The kubelet
	// truncates it to 63 characters, exactly as it does the nodename, so nothing
	// is lost relative to os.hostname() -- which stays as the last resort.
	const configured = config().get('pod');
	if (configured) {
		return configured;
	}
	try {
		const named = fs.readFileSync(HOSTNAME_FILE, 'utf8').trim();
		if (named) {
			return named;
		}
	} catch (err) {
		OUTPUT.appendLine(`cannot read ${HOSTNAME_FILE}: ${err.message}`);
	}
	return os.hostname();
}

function execArgs(rest) {
	return ['exec', '-n', namespace(), podName(), '-c', config().get('container'), '--'].concat(rest);
}

/* -- terminals ---------------------------------------------------------- */

/**
 * A terminal this extension writes into directly, with an optional one-line
 * prompt. Writes issued before the terminal is first revealed are buffered: the
 * Pseudoterminal contract drops anything fired before open().
 */
function createWritableTerminal(name) {
	const writeEmitter = new vscode.EventEmitter();
	let opened = false;
	let pending = '';
	let child = null;
	let forward = false;
	let dimensions = null;
	let prompting = null;

	function emit(text) {
		if (opened) {
			writeEmitter.fire(text);
		} else {
			pending += text;
		}
	}

	/**
	 * Output always lands above the prompt: the prompt line is wiped first and
	 * repainted afterwards, so a half-typed command survives a job's messages.
	 */
	function write(text) {
		if (prompting) {
			emit(`\r${CLEAR_LINE}`);
		}
		emit(text.replace(/\r?\n/g, '\r\n'));
		if (prompting) {
			redraw();
		}
	}

	function eraseOne() {
		// Back up, overwrite with a space, back up again: the portable way to
		// rub out a character on a terminal.
		emit('\b \b');
	}

	/** Repaint the whole input line, for edits that are not one character. */
	function redraw() {
		emit(`\r${CLEAR_LINE}${PROMPT}${prompting.buffer}`);
	}

	function submitLine() {
		const line = prompting.buffer.trim();
		prompting.buffer = '';
		emit('\r\n');

		// An empty line gives another prompt and `clear` wipes the screen, both
		// the way a shell behaves. This prompt is where the user does their
		// typing, so it should not surprise them.
		if (line === '') {
			emit(PROMPT);
			return;
		}
		if (line === 'clear') {
			emit(CLEAR_SCREEN + PROMPT);
			return;
		}

		const state = prompting;
		prompting = null;
		state.onSubmit(line);
	}

	function cancel() {
		const state = prompting;
		prompting = null;
		emit('^C\r\n');
		state.onSubmit('');
	}

	// The answer may come from the container, so the line can have moved on by
	// the time it arrives: a second Tab is dropped while one is in flight, and
	// a stale answer is thrown away rather than applied to a different line.
	async function completeBuffer() {
		const state = prompting;
		if (!state.complete || state.completing) {
			return;
		}

		const asked = state.buffer;
		state.completing = true;
		let result;
		try {
			result = await state.complete(asked);
		} finally {
			state.completing = false;
		}
		if (!result || prompting !== state || state.buffer !== asked) {
			return;
		}

		if (result.buffer && result.buffer !== state.buffer) {
			state.buffer = result.buffer;
			redraw();
		}
		if (result.listing && result.listing.length) {
			emit(`\r\n${result.listing.join('  ')}\r\n`);
			redraw();
		}
	}

	function handlePrompt(data) {
		for (let i = 0; i < data.length; i++) {
			const ch = data[i];

			if (ch === '\r' || ch === '\n') {
				submitLine();
				return;
			}
			if (ch === CTRL_C) {
				cancel();
				return;
			}
			if (ch === TAB) {
				completeBuffer();
				return;
			}
			if (ch === BACKSPACE || ch === '\b') {
				if (prompting.buffer) {
					prompting.buffer = prompting.buffer.slice(0, -1);
					eraseOne();
				}
				continue;
			}
			if (ch === ESC) {
				// Up recalls the previous command; any other escape sequence is
				// dropped whole rather than echoed as garbage.
				if (data.slice(i, i + ARROW_UP.length) === ARROW_UP) {
					const previous = lastCommand();
					if (previous) {
						prompting.buffer = previous;
						redraw();
					}
				}
				return;
			}
			if (ch >= ' ') {
				prompting.buffer += ch;
				emit(ch);
			}
		}
	}

	const pty = {
		onDidWrite: writeEmitter.event,
		open() {
			opened = true;
			if (pending) {
				writeEmitter.fire(pending);
				pending = '';
			}
		},
		close() {
			if (child) {
				child.kill();
				child = null;
			}
		},
		setDimensions(size) {
			dimensions = size;
		},
		handleInput(data) {
			if (prompting) {
				handlePrompt(data);
				return;
			}
			if (!child) {
				return;
			}
			// A child on the far end of a pty gets everything typed, untouched:
			// the pty turns Ctrl+C into a signal itself, and `top` or `less`
			// need the other keys.
			if (forward && child.stdin && child.stdin.writable) {
				child.stdin.write(data);
				return;
			}
			// Otherwise Ctrl+C is the only input worth honouring; there is no
			// shell here to hand anything else to.
			if (data === CTRL_C) {
				emit('^C\r\n');
				child.kill('SIGINT');
			}
		}
	};

	const terminal = vscode.window.createTerminal({ name, pty });

	return {
		terminal,
		write,
		attach(proc, forwardInput) {
			child = proc;
			forward = Boolean(forwardInput);
		},
		/** The terminal's size, or null before it has ever been laid out. */
		size() {
			return dimensions;
		},
		isPrompting() {
			return prompting !== null;
		},
		/**
		 * Read one line. `onSubmit` gets '' if the user cancelled. `complete`
		 * is called on Tab with the current buffer and may return
		 * `{buffer, listing}`.
		 */
		prompt({ hint, prefill, complete, onSubmit }) {
			write((hint ? `\n${hint}\n` : '') + PROMPT);
			prompting = { buffer: '', complete, onSubmit };
			if (prefill) {
				prompting.buffer = prefill;
				emit(prefill);
			}
		}
	};
}

let controlTerm = null;
let logsTerm = null;
// The `tail` behind logsTerm while it runs, null once it has ended.
let logsProc = null;

function control() {
	if (!controlTerm) {
		controlTerm = createWritableTerminal('FluidCR');
	}
	return controlTerm;
}

/** Write to the control terminal and bring it to the front. */
function report(text) {
	const term = control();
	term.write(text.endsWith('\n') ? text : text + '\n');
	// preserveFocus: reveal the terminal without stealing the keyboard.
	term.terminal.show(true);
}

/* -- trainer ------------------------------------------------------------ */

// Long enough for a round trip to the cluster, and short enough that a wedged
// call gives up while the user is still watching.
const EXEC_TIMEOUT = 30000;

/** Run kubectl and resolve with its stdout. */
function runKubectl(args, timeout) {
	OUTPUT.appendLine(`$ ${kubectl()} ${args.join(' ')}`);

	return new Promise((resolve, reject) => {
		execFile(kubectl(), args, { timeout: timeout || EXEC_TIMEOUT }, (err, stdout, stderr) => {
			if (stdout) {
				OUTPUT.appendLine(stdout.trimEnd());
			}
			if (stderr) {
				OUTPUT.appendLine(stderr.trimEnd());
			}
			if (err) {
				reject(new Error(stderr.trim() || err.message));
				return;
			}
			resolve(stdout);
		});
	});
}

/**
 * Run a shell snippet inside the trainer container. Resolves with stdout.
 *
 * `timeout` is for the commands that wait on the job rather than on the
 * cluster: pausing the ranks returns only once each of them has reached a safe
 * point, which is a training step away, not a round trip away.
 */
function execInTrainer(script, timeout) {
	return runKubectl(execArgs(['sh', '-c', script]), timeout);
}

/**
 * PIDs of every running launcher.
 *
 * `run` chooses the transport. Start and Stop pass the session, where this
 * costs 7ms instead of 130ms and is the whole of what they do. Checkpoint
 * leaves it at kubectl: it goes on to spend seconds in the container and then
 * minutes in CRIU, so a tenth of a second buys nothing, and its other commands
 * are parsed as structure, which the session's pty is no good for.
 */
async function launcherPids(run) {
	// pgrep exits 1 when nothing matches, which both runners report as an
	// error, so the `|| true` keeps that out of the rejection path.
	const out = await (run || execInTrainer)(`pgrep -f "${LAUNCHER_PATTERN}" || true`);
	return out.split('\n').map((line) => line.trim()).filter(Boolean);
}

/*
 * `python train.py` becomes `python -u train.py`: the launcher redirects the
 * job's stdout into a file, and without -u the interpreter block-buffers it,
 * so the log stays empty for minutes at a time.
 */
function unbuffer(command) {
	const parts = command.trim().split(/\s+/);
	const isPython = /^python[0-9.]*$/.test(parts[0]);
	if (!isPython || parts.includes('-u')) {
		return command.trim();
	}
	return [parts[0], '-u', ...parts.slice(1)].join(' ');
}

function buildStartScript(command) {
	const cfg = config();
	const workdir = cfg.get('workdir');
	const logFile = cfg.get('logFile');
	const launcherArgs = (cfg.get('launcherArgs') || []).join(' ');
	const logDir = logFile.replace(/\/[^/]*$/, '');

	// The old log is removed rather than appended to: a run's log is only ever
	// read against that run, and a kept one makes `tail -n 200` show the tail of
	// the previous job. Nothing is lost that matters, because a checkpoint
	// carries its own copy inside rootfs-diff.tar. Safe to do here because Start
	// has already refused to run while a launcher is alive, so no process holds
	// an fd on it.
	//
	// setsid makes the launcher a session leader, so it survives this exec
	// session ending and its PGID equals its PID, which is what lets Stop
	// signal the whole job with a single negative kill.
	//
	// The braces matter: `&` binds to the whole AND-list, so without them the
	// `cd`, the `mkdir` and the `rm` are backgrounded too, in a shell that stays
	// on as the launcher's parent with the fds it was started with. Reparented
	// to the container's init, that shell is inside what a checkpoint dumps,
	// while the terminal on its fd 1 is not -- CRIU stops at "dangling tty with
	// sid N on peer fd 1" and the dump fails. Backgrounding the launcher alone
	// puts the redirection on the only process that survives, so nothing in the
	// job's tree holds anything but the log file. It also means a bad workdir is
	// reported now instead of vanishing into a background exit status.
	const prepare = [
		`cd ${workdir}`,
		`mkdir -p ${logDir}`,
		`rm -f ${logFile}`
	].join(' && ');

	const launch = `setsid nohup fluidcr-launcher ${launcherArgs} ${unbuffer(command)}`
		+ ` >> ${logFile} 2>&1 < /dev/null &`;

	return `${prepare} && { ${launch} }`;
}

/* -- checkpoint --------------------------------------------------------- */

// Pausing the ranks, and letting them go again. The pause is what makes the
// dump usable: each rank stops at a step boundary and the launcher holds the
// weights in a memfd it keeps open, so the container image carries a state that
// is consistent rather than one caught mid-step.
const PAUSE_COMMAND = 'fluidcr-ctrl checkpoint --rank all';
const RESUME_COMMAND = 'fluidcr-ctrl resume --all';

// A worker that took the signal. The rank branch prints only these three:
// `checkpoint-signalled`, `skipped-no-gpu` for a worker holding no GPU, and
// `gone` for one that exited between being registered and being signalled.
const RANK_SIGNALLED = /^PID\s+\d+:\s+checkpoint-signalled$/;

// `fluidcr-ctrl status` costs about two seconds, nearly all of it the Python
// interpreter starting, so the poll below is deliberately unhurried.
const PARK_POLL_INTERVAL = 2000;

function delay(ms) {
	return new Promise((resolve) => setTimeout(resolve, ms));
}

/** The trainer's status snapshot, as `fluidcr-ctrl status` prints it. */
async function trainerStatus() {
	const output = await execInTrainer('fluidcr-ctrl status');
	try {
		return JSON.parse(output);
	} catch (err) {
		throw new Error(`cannot read the job status: ${output.trim() || err.message}`);
	}
}

/**
 * Wait until the job has come to rest on its lock.
 *
 * `gpu_workers_alive` at zero with a lock present is what fluidcr's own status
 * snapshot calls the only safe moment to take a container checkpoint: the
 * worker has saved its state into the launcher's memfd, released its VRAM and
 * exited, and the launcher is parked at the lock. Dumping earlier catches a
 * process still holding GPU memory.
 *
 * Nothing here is matched against a PID. The signal reached a worker that was
 * alive and on the GPU, so only that worker leaving can take the count to
 * zero; a lock left behind by an abandoned round cannot bring that about by
 * itself.
 */
async function waitForPark(seconds) {
	const deadline = Date.now() + seconds * 1000;

	for (;;) {
		const snapshot = await trainerStatus();
		const locks = snapshot.locks || [];
		if (snapshot.gpu_workers_alive === 0 && locks.length > 0) {
			return;
		}
		if (Date.now() >= deadline) {
			throw new Error(`the job had not stopped ${seconds}s after the signal `
				+ `(gpu_workers_alive ${snapshot.gpu_workers_alive}, ${locks.length} lock(s))`);
		}
		await delay(PARK_POLL_INTERVAL);
	}
}

/**
 * Pause the job and wait for it to stop. Throws if it does not.
 *
 * `fluidcr-ctrl checkpoint --rank all` bumps the generation, writes the
 * manifest and sends SIGUSR1, then returns: `checkpoint-signalled` says the
 * signal was delivered, not that the job stopped. Only the `--pid` branch
 * waits, and only it can answer `checkpoint-ready`. So the waiting is done
 * here instead, against the status snapshot.
 */
async function pauseRanks() {
	const output = await execInTrainer(PAUSE_COMMAND, config().get('pauseTimeout') * 1000);
	if (output.trim()) {
		report(output.trim());
	}

	const statuses = output.split('\n')
		.map((line) => line.trim())
		.filter((line) => line.startsWith('PID '));

	if (statuses.length === 0) {
		// No GPU worker was registered, so nothing was signalled. The CLI prints
		// why, and that has already been reported above.
		throw new Error('no worker answered the checkpoint signal');
	}

	const missed = statuses.filter((line) => !RANK_SIGNALLED.test(line));
	if (missed.length > 0) {
		throw new Error(`not every worker was signalled: ${missed.join('; ')}`);
	}

	await waitForPark(config().get('pauseTimeout'));
}

/**
 * The kubelet that owns this pod, as a host and a port.
 *
 * checkpoint-pod-vscode-server.sh posts to `localhost:10250`, which is the
 * kubelet only because the script runs on the node itself. From inside the pod
 * the address has to be looked up, and `status.hostIP` is the field to read:
 * it follows the pod when it is restored onto another node, so nothing here is
 * tied to the node this example happens to be pinned to.
 */
async function kubeletHost() {
	const port = config().get('kubeletPort');

	const configured = config().get('nodeIp');
	if (configured) {
		return { host: configured, port };
	}

	const args = ['get', 'pod', podName(), '-n', namespace(), '-o', 'jsonpath={.status.hostIP}'];
	const host = (await runKubectl(args)).trim();
	if (!host) {
		throw new Error(`pod ${podName()} reports no node address`);
	}
	return { host, port };
}

/**
 * POST to the kubelet's checkpoint endpoint. Resolves with `{status, body}`:
 * an HTTP error is an answer rather than a failure here, because the kubelet
 * explains itself in the body and that is the part worth showing.
 */
function postCheckpoint(target, path, token, seconds) {
	const deadline = (seconds + 60) * 1000;

	return new Promise((resolve, reject) => {
		const request = https.request({
			host: target.host,
			port: target.port,
			path,
			method: 'POST',
			headers: {
				Authorization: `Bearer ${token}`,
				'Content-Type': 'application/json',
				'Content-Length': 2
			},
			// The kubelet serves a certificate issued for the node, signed by a CA
			// this container holds no copy of. curl is given -k for the same reason.
			rejectUnauthorized: false,
			// The dump is the slow part, so the socket has to outlive the deadline
			// handed to the kubelet; otherwise the answer arrives after the wait.
			timeout: deadline
		}, (response) => {
			let body = '';
			response.setEncoding('utf8');
			response.on('data', (chunk) => { body += chunk; });
			response.on('end', () => resolve({ status: response.statusCode, body: body.trim() }));
		});

		request.on('timeout', () => request.destroy(new Error(`no answer within ${deadline / 1000}s`)));
		request.on('error', reject);
		request.end('{}');
	});
}

/**
 * Ask the kubelet to dump the trainer container. Resolves with the archives it
 * reports having written, which sit on the node, not in this pod.
 *
 * The pod's own service account token is sent rather than one minted for a
 * dedicated account: it is already mounted in this container, and the kubelet
 * authorises it the same way, through a SubjectAccessReview on
 * `nodes/checkpoint` (rbac-exec.yaml).
 */
async function dumpContainer() {
	let token;
	try {
		token = fs.readFileSync(TOKEN_FILE, 'utf8').trim();
	} catch (err) {
		throw new Error(`cannot read the service account token from ${TOKEN_FILE}: ${err.message}`);
	}

	const target = await kubeletHost();
	const seconds = config().get('checkpointTimeout');
	const path = `/checkpoint/${namespace()}/${podName()}/${config().get('container')}`
		+ `?timeout=${seconds}`;

	report(`$ POST https://${target.host}:${target.port}${path}`);
	const response = await postCheckpoint(target, path, token, seconds);

	if (response.status !== 200) {
		// 401 and 403 are the ones to expect: the pod's service account needs
		// `create` on `nodes/checkpoint`, which rbac-exec.yaml grants.
		throw new Error(`kubelet answered ${response.status}: ${response.body || '(no body)'}`);
	}

	try {
		return JSON.parse(response.body).items || [];
	} catch (err) {
		// A 200 is the dump succeeding; the file names are a detail on top of it.
		OUTPUT.appendLine(`checkpoint answer is not the expected JSON: ${response.body}`);
		return [];
	}
}

/* -- path completion ---------------------------------------------------- */

function commonPrefix(names) {
	return names.reduce((acc, name) => {
		let i = 0;
		while (i < acc.length && i < name.length && acc[i] === name[i]) {
			i++;
		}
		return acc.slice(0, i);
	});
}

/**
 * Names in `dir` starting with `prefix`, directories marked with a slash.
 *
 * compgen, and the quoting around it, so that a half-typed `$(...)` or backtick
 * is completed as text instead of being run. The `cd` happens in a subshell, so
 * looking around leaves the session where it was.
 */
async function listEntries(dir, prefix) {
	const script = `(cd -- ${shellQuote(dir)} 2>/dev/null && compgen -f -- ${shellQuote(prefix)} `
		+ '| while IFS= read -r entry; do '
		+ `if [ -d "$entry" ]; then printf '%s/\\n' "$entry"; else printf '%s\\n' "$entry"; fi; `
		+ 'done)';

	const result = await runShellQuiet(script);
	// A session that cannot answer is the same as one with nothing to suggest:
	// a Tab is not worth an error line.
	return (result ? result.output : '').split('\n')
		.filter(Boolean)
		// compgen answers a leading dot with `.` and `..`, which are never what
		// the user is reaching for.
		.filter((name) => name !== './' && name !== '../');
}

/**
 * Tab completion for the last word of the prompt.
 *
 * The listing comes from the shell session rather than from the editor's own
 * filesystem. Only the workspace PVC is mounted in both containers, so as soon
 * as a `cd` leaves it the editor is looking at a different directory, or at
 * none at all. Asking the session also means completion follows its cwd for
 * free, without tracking it here.
 */
async function completePath(buffer) {
	const cut = buffer.lastIndexOf(' ');
	const head = buffer.slice(0, cut + 1);
	const token = buffer.slice(cut + 1);

	// Split on the last slash the user typed rather than through path.join, so
	// './' and trailing slashes survive completion untouched.
	const slash = token.lastIndexOf('/');
	const typedDir = token.slice(0, slash + 1);
	const prefix = token.slice(slash + 1);

	const names = (await listEntries(typedDir || '.', prefix))
		// Dotfiles only show once the user commits to one.
		.filter((name) => prefix.startsWith('.') || !name.startsWith('.'))
		.sort();

	if (names.length === 0) {
		return null;
	}

	if (names.length === 1) {
		const name = names[0];
		// A directory invites another Tab; a file is finished, so add the space.
		return { buffer: head + typedDir + name + (name.endsWith('/') ? '' : ' ') };
	}

	const shared = commonPrefix(names);
	if (shared.length > prefix.length) {
		return { buffer: head + typedDir + shared };
	}
	return { listing: names };
}

/* -- shell -------------------------------------------------------------- */

/**
 * Whether a line is a training run, i.e. `python <something>.py`.
 *
 * Both halves matter: the interpreter alone would catch `python --version` and
 * `python -c ...`, which are one-off shell commands and have no business being
 * detached into a launcher.
 */
function isTrainingCommand(command) {
	const parts = command.trim().split(/\s+/);
	return /^python[0-9.]*$/.test(parts[0]) && parts.slice(1).some((part) => part.endsWith('.py'));
}

// Commands that train but are not spelled `python <file>.py`, so they take the
// shell branch. Running one there is legal, just rarely what was meant, so it
// draws a warning rather than a refusal.
const TRAINING_LIKE = /^\s*(torchrun|deepspeed|accelerate)\b|\.sh\b/;

const TRAINING_LIKE_WARNING = '[fluidcr] Running as a plain shell command: no checkpoint, and the '
	+ 'job dies when this command ends.';

// The session's shell wears this as its prompt, so every command ends by
// announcing its own exit status in the output stream. SOH, because no ordinary
// program emits it.
const MARK = '';
const MARK_PATTERN = /(\d+)/;

/*
 * Aliases are lifted out of the rc files rather than sourced.
 *
 * Reading ~/.bashrc would define them properly, but its last line is
 * `eval "$(conda shell.bash hook)"` -- 15 seconds in this image. The alias
 * lines alone cost a fraction of a millisecond and are all the prompt needs.
 */
const ALIAS_SETUP = 'shopt -s expand_aliases; '
	+ `eval "$(sed -n 's/^[[:space:]]*\\(alias [^=]*=.*\\)$/\\1/p' ~/.bashrc ~/.bash_aliases 2>/dev/null)"; `;

function shellQuote(word) {
	return `'${word.replace(/'/g, `'\\''`)}'`;
}

let shell = null;

/** End the command the session is running, if the caller is still waiting. */
function finishShellCommand(session, code) {
	const resolve = session.awaiting;
	if (!resolve) {
		return;
	}
	session.awaiting = null;
	// A captured command was never meant to be seen, so neither is its status.
	if (session.capture === null) {
		if (code === null) {
			control().write('\n[shell session ended]\n');
		} else if (code) {
			control().write(`\n[exit ${code}]\n`);
		}
	}
	resolve(code);
}

/*
 * One shell in the trainer container, kept open for as long as the terminal is.
 *
 * Every `kubectl exec` costs about 145ms -- kubectl's own startup plus the trip
 * through the API server, kubelet and CRI-O -- and spending that on each
 * command reads as a stutter. A session pays it once; after that a command is a
 * few bytes written to a pty, like a local terminal. `cd` and exported
 * variables persist between commands for the same reason.
 *
 * The price is one bash process living in the container until the terminal is
 * closed. It is an ordinary exec session, the same kind the log stream already
 * leaves behind.
 */
function startShell() {
	const term = control();

	// --norc for the same 15 seconds the aliases dodge above: an interactive
	// shell reads ~/.bashrc, and this one is interactive by virtue of its tty.
	const args = ['exec', '-n', namespace(), '-i', '-t', podName(),
		'-c', config().get('container'), '--', 'bash', '--norc', '--noprofile'];

	// script(1) takes one string and hands it to sh, so every argument is
	// quoted here; nothing else parses this line.
	const line = [kubectl()].concat(args).map(shellQuote).join(' ');
	OUTPUT.appendLine(`$ ${SCRIPT_BIN} -qec ${line} /dev/null`);

	const session = {
		proc: spawn(SCRIPT_BIN, ['-qec', line, '/dev/null']),
		pending: '',
		awaiting: null,
		ready: false,
		// A string while a command's output is being collected instead of shown.
		capture: null
	};

	// Where a command's output goes: the terminal, or the caller that asked for
	// it quietly.
	const show = (text) => {
		if (session.capture === null) {
			term.write(text);
		} else {
			session.capture += text;
		}
	};

	const consume = (chunk) => {
		// script(1) opens its transcript with a pair of NUL bytes, which the
		// terminal would render as ^@.
		session.pending += chunk.toString().replace(/\0/g, '');

		let out = '';
		for (;;) {
			const match = MARK_PATTERN.exec(session.pending);
			if (!match) {
				break;
			}
			out += session.pending.slice(0, match.index);
			session.pending = session.pending.slice(match.index + match[0].length);

			if (session.ready) {
				// Flushed before the command is closed out, so that its output
				// cannot land after the `[exit N]` line or the next prompt.
				if (out) {
					show(out);
					out = '';
				}
				finishShellCommand(session, Number(match[1]));
			} else {
				// Everything up to the first marker is the shell's default
				// prompt and the echo of the setup line, both produced before
				// the setup had a chance to turn them off.
				session.ready = true;
				out = '';
			}
		}

		// A marker split across two chunks must not reach the terminal as text.
		const mark = session.pending.lastIndexOf(MARK);
		if (mark === -1) {
			out += session.pending;
			session.pending = '';
		} else {
			out += session.pending.slice(0, mark);
			session.pending = session.pending.slice(mark);
		}

		if (out && session.ready) {
			show(out);
		}
	};

	session.proc.stdout.on('data', consume);
	session.proc.stderr.on('data', consume);
	session.proc.on('error', (err) => term.write(`\n[shell failed: ${err.message}]\n`));
	session.proc.on('close', () => {
		if (shell === session) {
			shell = null;
		}
		finishShellCommand(session, null);
	});

	// Readline goes first: it would otherwise take the marker byte as its own
	// beginning-of-line key and wrap every command in bracketed-paste escapes.
	// The marker itself is written with ANSI-C quoting, so no control byte is
	// ever sent as input. PS2 is silenced so an unbalanced quote leaves no
	// stray '>' in the stream.
	session.proc.stdin.write(
		`set +o emacs; set +o vi; stty -echo; PS1=$'\\001$?\\001'; PS2=''; `
		+ `${ALIAS_SETUP}cd ${config().get('workdir')}\n`
	);

	term.attach(session.proc, true);
	return session;
}

function ensureShell() {
	if (shell && shell.proc.stdin.writable) {
		return shell;
	}
	shell = startShell();
	return shell;
}

/**
 * Run one command in the trainer container's session, streaming it into the
 * control terminal. Resolves when the command exits.
 */
function runShell(command) {
	return new Promise((resolve) => {
		if (!fs.existsSync(SCRIPT_BIN)) {
			// Without a pty the shell is not interactive, prints no prompt, and
			// there is nothing to read an exit status from.
			control().write(`\n[shell commands need ${SCRIPT_BIN}, which this container does not have]\n`);
			resolve();
			return;
		}

		let session;
		try {
			session = ensureShell();
		} catch (err) {
			control().write(`\n[cannot open a shell: ${err.message}]\n`);
			resolve();
			return;
		}

		// Enter can beat a Tab's answer back from the container. The completion
		// gives way here, which also hands the output stream back to the
		// terminal before the command starts writing to it.
		finishShellCommand(session, 0);

		OUTPUT.appendLine(`> ${command}`);
		session.awaiting = resolve;

		// A prefix, so a command ending in `&` still parses. -echo because the
		// prompt has already shown what was typed, and re-asserted every time
		// because a full-screen program may have turned it back on; the size
		// rides along so a resized terminal reaches the far end.
		const size = control().size();
		const dimensions = size ? ` rows ${size.rows} cols ${size.columns}` : '';
		session.proc.stdin.write(`stty -echo${dimensions} 2>/dev/null; ${command}\n`);
	});
}

/**
 * Run one command in the session and hand back `{code, output}` instead of
 * showing it. For the work behind a button or a Tab, where neither the command
 * nor its result belongs on screen.
 *
 * Answers null when the session could not take the command at all. A caller
 * that reads the output as an answer must tell that apart from an answer of
 * no output: "nothing matched" and "nothing ran" look the same otherwise, and
 * the second one reported as the first is how a button comes to claim
 * something it never did.
 */
function runShellQuiet(command) {
	return new Promise((resolve) => {
		if (!fs.existsSync(SCRIPT_BIN)) {
			resolve(null);
			return;
		}

		let session;
		try {
			session = ensureShell();
		} catch (err) {
			resolve(null);
			return;
		}
		if (session.awaiting) {
			// The session runs one command at a time, and the one in flight owns
			// the output stream.
			resolve(null);
			return;
		}

		session.capture = '';
		session.awaiting = (code) => {
			const captured = session.capture;
			session.capture = null;
			// A pty ends every line with CR LF; the callers all read lines.
			resolve({ code, output: captured.replace(/\r/g, '') });
		};
		session.proc.stdin.write(`stty -echo 2>/dev/null; ${command}\n`);
	});
}

/**
 * Run a command in the session the way `execInTrainer` runs one of its own:
 * resolves with stdout, throws on failure. The cost is the difference between
 * a few bytes down an open pty and a fresh `kubectl exec`, about 7ms against
 * 130ms, which is the whole of it for a command that only forks and signals.
 *
 * Not for anything whose output is parsed as structure. The session speaks
 * through a pty, so stderr is merged into stdout and a stray warning lands in
 * the middle of the answer.
 */
async function runInSession(command) {
	const result = await runShellQuiet(command);
	if (!result) {
		throw new Error('the shell session is busy');
	}
	if (result.code) {
		throw new Error(result.output.trim() || `exit ${result.code}`);
	}
	return result.output;
}

/* -- commands ----------------------------------------------------------- */

async function runStart(command) {
	rememberCommand(command);

	const script = buildStartScript(command);
	report(`$ ${script}`);

	try {
		// Wrapped in a subshell: the script ends in `&`, and a job backgrounded
		// by the session's own shell would have it announce `[1] <pid>` now and
		// `[1]+ Done` into the middle of whatever is on screen later. A subshell
		// has no job control, so neither line is ever printed.
		await runInSession(`( ${script} )`);
	} catch (err) {
		report(`start failed: ${err.message}`);
		vscode.window.showErrorMessage(`FluidCR: start failed: ${err.message}`);
		return;
	}

	report(`started "${command}" -- output goes to ${config().get('logFile')}`);
}

const HINT = 'Command to run in the trainer container. `python <file>.py` runs under '
	+ 'fluidcr-launcher, in the background; anything else runs here like a normal shell. '
	+ 'Tab completes paths, Up recalls, clear wipes the screen, Ctrl+C cancels.';

/**
 * Keep a prompt live in the control terminal.
 *
 * Every action re-arms it when it finishes, so the terminal is never a dead
 * window: Enter always gives a new line, `clear` and Tab always work, and a
 * command can be typed straight in without going through the button.
 */
function armPrompt(options) {
	const term = control();
	if (term.isPrompting()) {
		return term;
	}

	term.prompt({
		hint: (options && options.hint) ? HINT : null,
		prefill: (options && options.prefill) ? lastCommand() : '',
		complete: completePath,
		onSubmit: runPromptLine
	});
	return term;
}

async function runPromptLine(line) {
	if (!line) {
		// Ctrl+C, the way a shell drops the line and prompts again.
		armPrompt();
		return;
	}

	// Anything that is not a training run is just a command in the trainer
	// container: no launcher, no detaching, and the log file is left alone.
	if (!isTrainingCommand(line)) {
		if (TRAINING_LIKE.test(line)) {
			control().write(`${TRAINING_LIKE_WARNING}\n`);
		}
		await runShell(line);
		armPrompt();
		return;
	}

	let running;
	try {
		running = await launcherPids(runInSession);
	} catch (err) {
		report(`cannot reach the trainer container: ${err.message}`);
		armPrompt();
		return;
	}

	if (running.length > 0) {
		// Refusing is deliberate: a second launcher would fight the first for
		// the GPU and interleave its output into the same log file.
		report(`refusing to start: a training job is already running (PID ${running.join(', ')})`);
		armPrompt();
		return;
	}

	await runStart(line);
	armPrompt();
}

async function startTraining(command) {
	// A command passed in comes from the palette or the bridge body and skips
	// the prompt entirely.
	if (command && command.trim()) {
		await runPromptLine(command.trim());
		return;
	}

	const term = armPrompt({ hint: true, prefill: true });
	// Focus, not just reveal: the user is about to type into it.
	term.terminal.show();
}

const TAIL_ARGS = ['tail', '-n', '200', '-F'];

/*
 * Kill any log tail left behind in the trainer container.
 *
 * Closing the terminal kills the local kubectl, but the `tail` on the far side
 * outlives it: an exec session has no controlling terminal, so nothing sends it
 * a SIGHUP, and it only notices the closed pipe when it next has something to
 * write -- which, on a quiet log, is never. Without this every click on View
 * logs would leave one more behind. Giving the exec a pty does not help; that
 * was measured.
 *
 * The bracket keeps the pattern from matching the `sh -c` that carries it.
 */
function killStrayTails() {
	const pattern = `t[a]il ${TAIL_ARGS.slice(1).join(' ')} ${config().get('logFile')}`;
	// pkill exits 1 when nothing matched, which is the normal case.
	return execInTrainer(`pkill -f '${pattern}' || true`).catch((err) => {
		OUTPUT.appendLine(`could not clean up old log tails: ${err.message}`);
	});
}

// Cleared once the stream is running. Starting one takes a round trip to the
// cluster, and until it finishes `logsTerm` is still null, so a second click
// arriving in that window would find nothing to dispose, clean up a tail that
// has not been started yet, and leave two streams on the same file.
let openingLogs = false;

async function viewLogs() {
	if (openingLogs) {
		return;
	}
	openingLogs = true;
	try {
		await openLogs();
	} finally {
		openingLogs = false;
	}
}

async function openLogs() {
	// Already streaming: bring it forward and leave it alone. Tearing it down
	// to build the same thing again costs a round trip to the cluster, and for
	// as long as that takes the panel has no log terminal to show, so it falls
	// back to the prompt -- which is the flash. Nothing about the stream goes
	// stale in the meantime: `tail -F` follows the path, so it picks up the new
	// file by itself when Start truncates the log.
	if (logsTerm && logsProc) {
		logsTerm.terminal.show();
		return;
	}

	const previous = logsTerm;

	// Before the new stream, not after: two tails on one file would double
	// every line. This also ends the previous stream, whose terminal is still
	// the one on screen -- closing it first would hand the panel back to the
	// prompt for as long as this takes, which reads as a flash.
	await killStrayTails();

	if (previous) {
		// Cleared before the dispose, not after: closing a terminal is also what
		// the user does by hand, and the handler for that sweeps the tails. Were
		// it to recognise this one, its sweep would land on the stream started
		// just below.
		logsTerm = null;
		previous.terminal.dispose();
	}

	// Nothing awaits between here and the show() below, so the panel goes
	// straight from the old log to the new one.
	const term = createWritableTerminal('FluidCR logs');
	logsTerm = term;

	// -F rather than -f so the tail reattaches if the log is rotated, and so it
	// waits for the file instead of failing when no job has ever run.
	const args = execArgs(TAIL_ARGS.concat(config().get('logFile')));
	OUTPUT.appendLine(`$ ${kubectl()} ${args.join(' ')}`);

	const proc = spawn(kubectl(), args);
	logsProc = proc;
	term.attach(proc);

	proc.stdout.on('data', (chunk) => term.write(chunk.toString()));
	proc.stderr.on('data', (chunk) => term.write(chunk.toString()));
	proc.on('error', (err) => term.write(`\n[kubectl failed: ${err.message}]\n`));
	proc.on('exit', (code, signal) => {
		if (logsProc === proc) {
			logsProc = null;
		}
		term.write(`\n[log stream ended: ${signal ? `signal ${signal}` : `exit ${code}`}]\n`);
	});

	// Focus, not just reveal. The panel shows whichever terminal holds the
	// keyboard, so revealing this one while the prompt keeps focus puts the
	// prompt straight back on screen -- the log opens and is never seen.
	term.terminal.show();
}

async function stopTraining() {
	let pids;
	try {
		pids = await launcherPids(runInSession);
	} catch (err) {
		report(`\ncannot reach the trainer container: ${err.message}`);
		vscode.window.showErrorMessage(`FluidCR: ${err.message}`);
		focusPrompt();
		return;
	}

	if (pids.length === 0) {
		report('\nno training job is running');
		focusPrompt();
		return;
	}

	// Asked after the PID lookup so nothing is asked when there is nothing to
	// stop.
	if (config().get('confirmStop')) {
		const answer = await vscode.window.showWarningMessage(
			'Stop the training job?',
			{
				modal: true,
				detail: 'Training state is lost. The weights live only in the launcher\'s '
					+ 'memfd and there is no copy on disk, so checkpoint first if you need them.'
			},
			'Stop training'
		);
		if (answer !== 'Stop training') {
			focusPrompt();
			return;
		}
	}

	// Every launcher is signalled, not just the first: a job left behind would
	// keep holding the GPU while the UI claims training is stopped. The minus
	// sign targets the process group, so workers go down with the launcher.
	const script = pids.map((pid) => `kill -TERM -${pid}`).join('; ');
	report(`\n$ ${script}`);

	try {
		await runInSession(script);
	} catch (err) {
		report(`stop failed: ${err.message}`);
		vscode.window.showErrorMessage(`FluidCR: stop failed: ${err.message}`);
		focusPrompt();
		return;
	}

	report(`sent SIGTERM to process group${pids.length > 1 ? 's' : ''} ${pids.join(', ')}`);
	focusPrompt();
}

const CHECKPOINT_DETAIL = 'Checkpointing will pause the training job at its next safe point. '
	+ 'The job stays paused until Resume training. Do you want to continue?';

/**
 * Pause the job, then have the kubelet dump the trainer container.
 *
 * The job is deliberately left paused afterwards, including when the dump
 * fails: releasing it would move it past the state the archive holds, and a
 * retry needs that state. Resume training is the way out.
 *
 * One round at a time: the panel button re-enables itself as soon as the click
 * has been delivered, and a second dump of the same container while the first
 * is still running is answered by the kubelet with an error, having disturbed
 * a job that is already paused.
 */
let checkpointing = false;

async function checkpointTraining() {
	if (checkpointing) {
		return;
	}
	checkpointing = true;
	try {
		await runCheckpoint();
	} finally {
		checkpointing = false;
	}
}

async function runCheckpoint() {
	let pids;
	try {
		pids = await launcherPids();
	} catch (err) {
		report(`\ncannot reach the trainer container: ${err.message}`);
		vscode.window.showErrorMessage(`FluidCR: ${err.message}`);
		focusPrompt();
		return;
	}

	if (pids.length === 0) {
		report('\nno training job is running');
		focusPrompt();
		return;
	}

	const answer = await vscode.window.showWarningMessage(
		'Checkpoint the training job?',
		{ modal: true, detail: CHECKPOINT_DETAIL },
		'Checkpoint training'
	);
	if (answer !== 'Checkpoint training') {
		focusPrompt();
		return;
	}

	report(`\n$ ${PAUSE_COMMAND}`);
	try {
		await pauseRanks();
	} catch (err) {
		// Nothing has been dumped yet, but a rank may well be sitting on its
		// lock, so the way back is the same as after a failed dump.
		report(`pause failed: ${err.message}`);
		report('use Resume training before starting another round');
		vscode.window.showErrorMessage(`FluidCR: pause failed: ${err.message}`);
		focusPrompt();
		return;
	}
	report('job paused, GPU released');

	let archives;
	try {
		archives = await dumpContainer();
	} catch (err) {
		report(`checkpoint failed: ${err.message}`);
		report('the job is still paused -- use Resume training to let it continue');
		vscode.window.showErrorMessage(`FluidCR: checkpoint failed: ${err.message}`);
		focusPrompt();
		return;
	}

	report(archives.length
		? `checkpoint written on the node: ${archives.join(', ')}`
		: 'checkpoint done');
	report('the job stays paused until Resume training');
	vscode.window.showInformationMessage(
		'FluidCR: checkpoint done. The job stays paused until Resume training.'
	);
	focusPrompt();
}

// Every lock a resume would remove. The directory is read from the container's
// own environment, the same way ctrl.py reads it, so the two cannot disagree
// about where locks live. `pause-lock` is the survivor side of a partial
// migration: absent in a single-pod job, free to look for.
// A loop rather than `ls`: the session speaks through a pty, and ls formats
// for a terminal there, padding and laying its answer out in columns. This
// prints one path per line whatever it is talking to, and says nothing at all
// when a glob matches nothing. The trailing `true` keeps a last failed test
// from being read as the command failing.
const PENDING_LOCKS = 'for f in "${FLUIDCR_CHECKPOINT_DIR:-/checkpoint}"/*/lock '
	+ '"${FLUIDCR_CHECKPOINT_DIR:-/checkpoint}"/*/pause-lock; '
	+ 'do [ -e "$f" ] && printf "%s\\n" "$f"; done; true';

/**
 * Let a paused job carry on, whether or not it was ever dumped.
 *
 * `fluidcr-ctrl resume --all` is two seconds of Python interpreter and it
 * exits 0 with nothing to do, having deleted the migration manifest, which is
 * there after every round. So the question is asked directly instead: a lock
 * on disk is what a resume removes, and looking for one is a shell builtin
 * away. With nothing paused the button answers in milliseconds and the
 * container is left alone.
 */
async function resumeTraining() {
	let locks;
	try {
		locks = await runInSession(PENDING_LOCKS);
	} catch (err) {
		report(`\nresume failed: ${err.message}`);
		vscode.window.showErrorMessage(`FluidCR: resume failed: ${err.message}`);
		focusPrompt();
		return;
	}

	if (!locks.trim()) {
		report('\nnothing to resume: no job is paused');
		focusPrompt();
		return;
	}
	OUTPUT.appendLine(`pending locks:\n${locks.trimEnd()}`);

	report(`\n$ ${RESUME_COMMAND}`);
	try {
		await runInSession(RESUME_COMMAND);
	} catch (err) {
		report(`resume failed: ${err.message}`);
		vscode.window.showErrorMessage(`FluidCR: resume failed: ${err.message}`);
		focusPrompt();
		return;
	}

	report('training resumed, lock released');
	focusPrompt();
}

/** Stop shares the control terminal with Start, so it leaves a usable prompt. */
function focusPrompt() {
	armPrompt().terminal.show();
}

/* -- bridge ------------------------------------------------------------- */

const ROUTES = {
	'/start': 'fluidcr.startTraining',
	'/logs': 'fluidcr.viewLogs',
	'/checkpoint': 'fluidcr.checkpointTraining',
	'/resume': 'fluidcr.resumeTraining',
	'/stop': 'fluidcr.stopTraining'
};

function readBody(req) {
	return new Promise((resolve) => {
		let body = '';
		req.on('data', (chunk) => {
			body += chunk;
			if (body.length > 8192) {
				req.destroy();
			}
		});
		req.on('end', () => resolve(body));
		req.on('error', () => resolve(''));
	});
}

function startBridge(context) {
	const port = config().get('bridgePort');

	const server = http.createServer(async (req, res) => {
		const route = (req.url || '').split('?')[0].replace(/\/$/, '') || '/';
		const command = ROUTES[route];

		res.setHeader('Content-Type', 'application/json');
		if (!command) {
			res.writeHead(404);
			res.end(JSON.stringify({ error: 'unknown action' }));
			return;
		}

		let payload = {};
		try {
			const body = await readBody(req);
			payload = body ? JSON.parse(body) : {};
		} catch (err) {
			OUTPUT.appendLine(`bridge: ignoring unparsable body on ${route}: ${err.message}`);
		}

		// The command owns all user interaction and error reporting, so the
		// response only says the click was delivered.
		vscode.commands.executeCommand(command, payload.command);
		res.writeHead(200);
		res.end(JSON.stringify({ ok: true, command }));
	});

	server.on('error', (err) => {
		OUTPUT.appendLine(`bridge failed on port ${port}: ${err.message}`);
		vscode.window.showErrorMessage(
			`FluidCR: panel buttons unavailable, port ${port} is not usable (${err.message}).`
		);
	});

	server.listen(port, '127.0.0.1', () => {
		OUTPUT.appendLine(`bridge listening on 127.0.0.1:${port}`);
	});

	context.subscriptions.push({ dispose: () => server.close() });
}

function activate(context) {
	extensionContext = context;

	context.subscriptions.push(
		OUTPUT,
		vscode.commands.registerCommand('fluidcr.startTraining', startTraining),
		vscode.commands.registerCommand('fluidcr.viewLogs', viewLogs),
		vscode.commands.registerCommand('fluidcr.checkpointTraining', checkpointTraining),
		vscode.commands.registerCommand('fluidcr.resumeTraining', resumeTraining),
		vscode.commands.registerCommand('fluidcr.stopTraining', stopTraining),
		vscode.window.onDidCloseTerminal((terminal) => {
			if (controlTerm && terminal === controlTerm.terminal) {
				controlTerm = null;
			}
			if (logsTerm && terminal === logsTerm.terminal) {
				logsTerm = null;
				logsProc = null;
				killStrayTails();
			}
		})
	);
	startBridge(context);
}

function deactivate() { }

module.exports = { activate, deactivate };
