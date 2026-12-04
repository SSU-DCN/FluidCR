/*
 * FluidCR panel buttons.
 *
 * Adds the FluidCR buttons to the panel title bar, immediately to the right of
 * the view tabs (PROBLEMS / OUTPUT / DEBUG CONSOLE / TERMINAL / PORTS).
 *
 * VS Code exposes no contribution point for that location, so the buttons are
 * built directly in the DOM. Every class name used below is internal to the
 * workbench and carries no compatibility guarantee across code-server
 * upgrades; the layout was read off code-server 4.136.2 / VS Code 1.136.1.
 *
 * This script runs in the browser page and cannot reach the extension host, so
 * a click is sent to the FluidCR extension's loopback listener through
 * code-server's /proxy/<port>/ route. Everything the click then does -- the
 * prompt, the terminals, the errors -- happens on the extension side.
 *
 * Installed by ui/install.sh into
 *   lib/vscode/out/vs/code/browser/workbench/fluidcr-panel.js
 */
(function () {
	'use strict';

	var PANEL_ID = 'workbench.parts.panel';
	var MARKER = 'fluidcr-panel-actions';

	// Must match fluidcr.bridgePort in the extension's package.json.
	var BRIDGE_PORT = 39217;

	// code-server's own root path. It is "/" when code-server is served
	// directly, but a reverse proxy may serve it under a path prefix (the
	// ml-platform serves it under /workloads/<user>/kernels/<id>/vscode/).
	// The workbench page is served at that root, so the directory part of
	// the page's path is the prefix.
	var ROOT = window.location.pathname.replace(/[^/]*$/, '');

	var BUTTONS = [
		{
			id: 'start',
			route: '/start',
			icon: 'codicon-terminal',
			label: 'CNLab bash',
			title: 'Open the CNLab bash terminal and focus its prompt'
		},
		{
			id: 'logs',
			route: '/logs',
			icon: 'codicon-output',
			label: 'View logs',
			title: 'Stream the training log in a terminal'
		},
		{
			id: 'checkpoint',
			route: '/checkpoint',
			icon: 'codicon-device-camera',
			label: 'Checkpoint training',
			title: 'Pause the ranks and have the kubelet checkpoint the trainer container'
		},
		{
			id: 'resume',
			route: '/resume',
			icon: 'codicon-debug-continue',
			label: 'Resume training',
			title: 'Let a paused training job carry on'
		},
		{
			id: 'stop',
			route: '/stop',
			icon: 'codicon-debug-stop',
			label: 'Stop training',
			title: 'Stop the running training job',
			danger: true
		}
	];

	var CSS = [
		'.' + MARKER + '{display:flex;align-items:center;flex:0 0 auto;gap:2px;padding:0 4px;}',
		'.' + MARKER + ' .fluidcr-btn{display:flex;align-items:center;gap:4px;height:22px;padding:0 6px;',
		'border:none;border-radius:4px;background:transparent;cursor:pointer;white-space:nowrap;',
		// Uppercase through CSS, the way the workbench renders its own panel
		// tabs, so the accessible name stays in normal case.
		'font-family:inherit;font-size:11px;text-transform:uppercase;',
		'color:var(--vscode-icon-foreground);}',
		'.' + MARKER + ' .fluidcr-btn:hover{background:var(--vscode-toolbar-hoverBackground);}',
		'.' + MARKER + ' .fluidcr-btn:active{background:var(--vscode-toolbar-activeBackground);}',
		'.' + MARKER + ' .fluidcr-btn:focus-visible{outline:1px solid var(--vscode-focusBorder);outline-offset:-1px;}',
		'.' + MARKER + ' .fluidcr-btn[disabled]{opacity:.5;cursor:default;}',
		'.' + MARKER + ' .fluidcr-btn .codicon{font-size:16px;}',
		// Stop sits next to Start and cannot be undone, so it colours on hover.
		'.' + MARKER + ' .fluidcr-btn.danger:hover{color:var(--vscode-errorForeground);}',
		'.fluidcr-toast{position:fixed;right:16px;bottom:40px;z-index:1000;padding:8px 12px;border-radius:4px;',
		'font-size:12px;pointer-events:none;opacity:0;transition:opacity .15s;',
		'background:var(--vscode-notifications-background,#333);color:var(--vscode-notifications-foreground,#fff);',
		'border:1px solid var(--vscode-notificationCenter-border,transparent);}',
		'.fluidcr-toast.visible{opacity:1;}'
	].join('');

	function injectStyle() {
		if (document.getElementById('fluidcr-panel-style')) {
			return;
		}
		var style = document.createElement('style');
		style.id = 'fluidcr-panel-style';
		style.textContent = CSS;
		document.head.appendChild(style);
	}

	var toastTimer = null;

	function toast(text) {
		var el = document.getElementById('fluidcr-toast');
		if (!el) {
			el = document.createElement('div');
			el.id = 'fluidcr-toast';
			el.className = 'fluidcr-toast';
			document.body.appendChild(el);
		}
		el.textContent = text;
		// Force a reflow so the transition replays on repeated clicks.
		void el.offsetWidth;
		el.classList.add('visible');
		clearTimeout(toastTimer);
		toastTimer = setTimeout(function () {
			el.classList.remove('visible');
		}, 4000);
	}

	function send(spec, button) {
		button.disabled = true;
		fetch(window.location.origin + ROOT + 'proxy/' + BRIDGE_PORT + spec.route, { method: 'POST' })
			.then(function (response) {
				if (!response.ok) {
					throw new Error('bridge returned ' + response.status);
				}
			})
			.catch(function (err) {
				// The usual cause is the extension not being loaded, which also
				// means no notification would ever appear from the other side.
				toast('FluidCR: ' + spec.label + ' failed (' + err.message + ')');
			})
			.then(function () {
				button.disabled = false;
			});
	}

	function makeButton(spec) {
		var button = document.createElement('button');
		button.className = 'fluidcr-btn' + (spec.danger ? ' danger' : '');
		button.type = 'button';
		button.title = spec.title;
		button.setAttribute('aria-label', spec.title);
		button.dataset.fluidcrAction = spec.id;

		var icon = document.createElement('span');
		icon.className = 'codicon ' + spec.icon;
		button.appendChild(icon);

		var label = document.createElement('span');
		label.textContent = spec.label;
		button.appendChild(label);

		button.addEventListener('click', function (event) {
			event.preventDefault();
			event.stopPropagation();
			send(spec, button);
		});

		return button;
	}

	function buildContainer() {
		var container = document.createElement('div');
		container.className = MARKER;
		BUTTONS.forEach(function (spec) {
			container.appendChild(makeButton(spec));
		});
		return container;
	}

	function ensureButtons() {
		var part = document.getElementById(PANEL_ID);
		if (!part) {
			return;
		}

		var title = part.querySelector(':scope > .composite.title');
		if (!title || title.querySelector('.' + MARKER)) {
			return;
		}

		injectStyle();

		// .title-actions holds the view actions plus maximise/close and is laid
		// out flush right, so inserting before it lands the buttons directly
		// after the last tab.
		var container = buildContainer();
		var titleActions = title.querySelector(':scope > .title-actions');
		if (titleActions) {
			title.insertBefore(container, titleActions);
		} else {
			title.appendChild(container);
		}
	}

	var scheduled = false;

	function schedule() {
		if (scheduled) {
			return;
		}
		scheduled = true;
		requestAnimationFrame(function () {
			scheduled = false;
			ensureButtons();
		});
	}

	function start() {
		schedule();
		// The workbench rebuilds the panel title whenever the panel is hidden,
		// moved or its position changes, which drops our container.
		new MutationObserver(schedule).observe(document.body, {
			childList: true,
			subtree: true
		});
	}

	if (document.readyState === 'loading') {
		document.addEventListener('DOMContentLoaded', start);
	} else {
		start();
	}
})();
