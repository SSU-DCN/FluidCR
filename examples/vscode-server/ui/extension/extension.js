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
const path = require('path');
const { execFile, spawn } = require('child_process');

const NAMESPACE_FILE = '/var/run/secrets/kubernetes.io/serviceaccount/namespace';
const BUNDLED_KUBECTL = '/opt/remote-dev/bin/kubectl';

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

	function completeBuffer() {
		if (!prompting.complete) {
			return;
		}
		const result = prompting.complete(prompting.buffer);
		if (!result) {
			return;
		}

		if (result.buffer && result.buffer !== prompting.buffer) {
			prompting.buffer = result.buffer;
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
		handleInput(data) {
			if (prompting) {
				handlePrompt(data);
				return;
			}
			// Otherwise Ctrl+C is the only input worth honouring; there is no
			// shell here to hand anything else to.
			if (data === CTRL_C && child) {
				emit('^C\r\n');
				child.kill('SIGINT');
			}
		}
	};

	const terminal = vscode.window.createTerminal({ name, pty });

	return {
		terminal,
		write,
		attach(proc) {
			child = proc;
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
 * Tab completion for the last word of the prompt, against the workdir.
 *
 * The workspace PVC is mounted into both containers at the same path, so the
 * editor's own filesystem already shows exactly what the trainer will see -- no
 * kubectl round trip needed.
 */
function completeWorkdirPath(buffer) {
	const workdir = config().get('workdir');

	const cut = buffer.lastIndexOf(' ');
	const head = buffer.slice(0, cut + 1);
	const token = buffer.slice(cut + 1);

	// Split on the last slash the user typed rather than through path.join, so
	// './' and trailing slashes survive completion untouched.
	const slash = token.lastIndexOf('/');
	const typedDir = token.slice(0, slash + 1);
	const prefix = token.slice(slash + 1);

	let entries;
	try {
		entries = fs.readdirSync(path.resolve(workdir, typedDir), { withFileTypes: true });
	} catch (err) {
		return null;
	}

	const names = entries
		.filter((entry) => entry.name.startsWith(prefix))
		// Dotfiles only show once the user commits to one.
		.filter((entry) => prefix.startsWith('.') || !entry.name.startsWith('.'))
		.map((entry) => entry.name + (entry.isDirectory() ? '/' : ''))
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

const HINT = 'Command to run in the trainer container. Tab completes paths, '
	+ 'Enter starts, Up recalls, clear wipes the screen, Ctrl+C cancels.';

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
		complete: completeWorkdirPath,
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

function viewLogs() {
	if (logsTerm) {
		logsTerm.terminal.dispose();
		logsTerm = null;
	}

	const term = createWritableTerminal('FluidCR logs');
	logsTerm = term;

	// -F rather than -f so the tail reattaches if the log is rotated, and so it
	// waits for the file instead of failing when no job has ever run.
	const args = execArgs(['tail', '-n', '200', '-F', config().get('logFile')]);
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
			}
		})
	);
	startBridge(context);
}

function deactivate() { }

module.exports = { activate, deactivate };
