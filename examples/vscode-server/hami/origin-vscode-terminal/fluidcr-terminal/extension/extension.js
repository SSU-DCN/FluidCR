// Only the trainer container is checkpointed, so a restored pod comes back
// with the job still running but none of the editor terminals that were
// showing it. On every window start this reopens one, when there is a job no
// other terminal is following. The work is done by bin/trainer-shell.
const { execFile } = require('child_process');
const path = require('path');
const vscode = require('vscode');

const ICON = new vscode.ThemeIcon('server-process');

// This extension host lives exactly as long as the window, give or take the
// server's reconnection grace time. trainer-shell watches it, so a terminal
// whose window is gone is hung up even though the server keeps its process.
const ENV = { FLUIDCR_WINDOW_PID: String(process.pid) };

function activate(context) {
  const shell = path.join(context.extensionPath, 'bin', 'trainer-shell');

  const hasJob = () => new Promise((resolve) => {
    execFile(shell, ['attach', '--check'], { timeout: 60000 }, (err) => resolve(!err));
  });

  const attach = () => {
    vscode.window.createTerminal({
      name: 'FluidCR job', shellPath: shell, shellArgs: ['attach'], iconPath: ICON, env: ENV,
    }).show();
  };

  context.subscriptions.push(
    vscode.window.registerTerminalProfileProvider('fluidcr.trainer', {
      provideTerminalProfile: () => new vscode.TerminalProfile({
        name: 'trainer', shellPath: shell, iconPath: ICON, env: ENV,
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

  hasJob().then((found) => { if (found) attach(); });
}

function deactivate() {}

module.exports = { activate, deactivate };
