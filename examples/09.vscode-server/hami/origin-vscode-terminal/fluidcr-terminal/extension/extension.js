// Only the trainer container is checkpointed, so a restored pod comes back
// with the job still running but none of the editor terminals that were
// showing it. A reloaded page is the same case: its old terminal lets go of
// the job (see bin/trainer-shell). Every CNLab bash takes such a job when it
// opens, so a window whose editor opens its default terminal needs nothing
// more; on every window start this opens one only when the job is still
// waiting after that. The work is done by bin/trainer-shell.
const { execFile } = require('child_process');
const path = require('path');
const vscode = require('vscode');

const ICON = new vscode.ThemeIcon('server-process');

// This extension host lives exactly as long as the window. trainer-shell
// watches it, so a terminal whose window is gone lets go of its job even
// though the server keeps its process.
const ENV = { FLUIDCR_WINDOW_PID: String(process.pid) };

// How long a starting window looks for a job to take. After a reload the old
// window's terminal lets go of the job a moment after this window starts, and
// stops the job if nobody has taken it 30 s after that.
const LOOK_FOR_JOB_MS = 30000;
const LOOK_INTERVAL_MS = 2000;
// How long a terminal the window already has is given to take a waiting job
// itself before one more is opened for it. Opening a terminal into the
// trainer takes about a second.
const LET_TERMINALS_TAKE_MS = 4000;

function activate(context) {
  const shell = path.join(context.extensionPath, 'bin', 'trainer-shell');

  const hasJob = () => new Promise((resolve) => {
    execFile(shell, ['attach', '--check'], { timeout: 60000 }, (err) => resolve(!err));
  });

  const attach = () => {
    vscode.window.createTerminal({
      name: 'CNLab bash', shellPath: shell, shellArgs: ['attach'], iconPath: ICON, env: ENV,
    }).show();
  };

  context.subscriptions.push(
    vscode.window.registerTerminalProfileProvider('fluidcr.trainer', {
      provideTerminalProfile: () => new vscode.TerminalProfile({
        name: 'CNLab bash', shellPath: shell, iconPath: ICON, env: ENV,
      }),
    }),
    vscode.commands.registerCommand('fluidcr.attach', async () => {
      if (await hasJob()) {
        attach();
      } else {
        vscode.window.showInformationMessage('FluidCR: no job to attach to.');
      }
    }),
  );

  (async () => {
    const until = Date.now() + LOOK_FOR_JOB_MS;
    let waitingSince = 0;
    while (Date.now() < until) {
      if (!(await hasJob())) {
        waitingSince = 0;
      } else if (vscode.window.terminals.length === 0
          || (waitingSince && Date.now() - waitingSince >= LET_TERMINALS_TAKE_MS)) {
        attach();
        return;
      } else if (!waitingSince) {
        waitingSince = Date.now();
      }
      await new Promise((resolve) => setTimeout(resolve, LOOK_INTERVAL_MS));
    }
  })();
}

function deactivate() {}

module.exports = { activate, deactivate };
