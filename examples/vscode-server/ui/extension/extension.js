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
const os = require('os');
const fs = require('fs');
const { execFile, spawn } = require('child_process');

const NAMESPACE_FILE = '/var/run/secrets/kubernetes.io/serviceaccount/namespace';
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
	// The container's hostname is the pod name, which keeps this working after a
	// restore into a differently named pod.
	return config().get('pod') || os.hostname();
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

/** Run a shell snippet inside the trainer container. Resolves with stdout. */
function execInTrainer(script) {
	const args = execArgs(['sh', '-c', script]);
	OUTPUT.appendLine(`$ ${kubectl()} ${args.join(' ')}`);

	return new Promise((resolve, reject) => {
		execFile(kubectl(), args, { timeout: 30000 }, (err, stdout, stderr) => {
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

/** PIDs of every running launcher. */
async function launcherPids() {
	// pgrep exits 1 when nothing matches, which execFile reports as an error,
	// so the `|| true` keeps that out of the rejection path.
	const out = await execInTrainer(`pgrep -f "${LAUNCHER_PATTERN}" || true`);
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
	return [
		`cd ${workdir}`,
		`mkdir -p ${logDir}`,
		`rm -f ${logFile}`,
		`setsid nohup fluidcr-launcher ${launcherArgs} ${unbuffer(command)} >> ${logFile} 2>&1 < /dev/null &`
	].join(' && ');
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

	const output = await runShellQuiet(script);
	return output.split('\n')
		.map((name) => name.replace(/\r/g, ''))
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
 * Run one command in the session and hand back its output instead of showing
 * it. For looking around the container -- what completion needs -- where
 * neither the command nor its result belongs on screen.
 *
 * Gives '' rather than failing: an answer that cannot be had is the same as no
 * matches, and a Tab is not worth an error line.
 */
function runShellQuiet(command) {
	return new Promise((resolve) => {
		if (!fs.existsSync(SCRIPT_BIN)) {
			resolve('');
			return;
		}

		let session;
		try {
			session = ensureShell();
		} catch (err) {
			resolve('');
			return;
		}
		if (session.awaiting) {
			// The session runs one command at a time, and the one in flight owns
			// the output stream.
			resolve('');
			return;
		}

		session.capture = '';
		session.awaiting = () => {
			const captured = session.capture;
			session.capture = null;
			resolve(captured);
		};
		session.proc.stdin.write(`stty -echo 2>/dev/null; ${command}\n`);
	});
}

/* -- commands ----------------------------------------------------------- */

async function runStart(command) {
	rememberCommand(command);

	const script = buildStartScript(command);
	report(`$ ${script}`);

	try {
		await execInTrainer(script);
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
		running = await launcherPids();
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
	if (logsTerm) {
		logsTerm.terminal.dispose();
		logsTerm = null;
	}

	// Before the new stream, not after: two tails on one file would double
	// every line.
	await killStrayTails();

	const term = createWritableTerminal('FluidCR logs');
	logsTerm = term;

	// -F rather than -f so the tail reattaches if the log is rotated, and so it
	// waits for the file instead of failing when no job has ever run.
	const args = execArgs(TAIL_ARGS.concat(config().get('logFile')));
	OUTPUT.appendLine(`$ ${kubectl()} ${args.join(' ')}`);

	const proc = spawn(kubectl(), args);
	term.attach(proc);

	proc.stdout.on('data', (chunk) => term.write(chunk.toString()));
	proc.stderr.on('data', (chunk) => term.write(chunk.toString()));
	proc.on('error', (err) => term.write(`\n[kubectl failed: ${err.message}]\n`));
	proc.on('exit', (code, signal) => {
		term.write(`\n[log stream ended: ${signal ? `signal ${signal}` : `exit ${code}`}]\n`);
	});

	term.terminal.show(true);
}

async function stopTraining() {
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
			report('\nstop cancelled');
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
		await execInTrainer(script);
	} catch (err) {
		report(`stop failed: ${err.message}`);
		vscode.window.showErrorMessage(`FluidCR: stop failed: ${err.message}`);
		focusPrompt();
		return;
	}

	report(`sent SIGTERM to process group${pids.length > 1 ? 's' : ''} ${pids.join(', ')}`);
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
		vscode.commands.registerCommand('fluidcr.stopTraining', stopTraining),
		vscode.window.onDidCloseTerminal((terminal) => {
			if (controlTerm && terminal === controlTerm.terminal) {
				controlTerm = null;
			}
			if (logsTerm && terminal === logsTerm.terminal) {
				logsTerm = null;
				killStrayTails();
			}
		})
	);
	startBridge(context);
}

function deactivate() { }

module.exports = { activate, deactivate };
