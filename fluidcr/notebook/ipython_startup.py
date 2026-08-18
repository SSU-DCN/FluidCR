"""
Auto-load the FluidCR notebook extension in a Jupyter kernel.

The admission webhook copies this file into a writable IPython profile at
``<IPYTHONDIR>/profile_default/startup/00-fluidcr.py`` when the pod carries
``fluidcr.dcnlab.com/notebook-autoload: "true"``, so a notebook needs no
``%load_ext`` line and the whole setup is driven from the pod spec.

It is also the file to bake into a kernel image by hand, at
``~/.ipython/profile_default/startup/00-fluidcr.py``, when overriding IPYTHONDIR
is not wanted.

IPython executes startup files with ``get_ipython`` in scope. Importing this as an
ordinary module is a no-op rather than an error, so nothing breaks if it ends up on
``sys.path``.
"""


def _load() -> None:
    try:
        ipython = get_ipython()  # noqa: F821 - injected by IPython at startup
    except NameError:
        # Imported as a module, not executed as an IPython startup file.
        return
    if ipython is None:
        return
    try:
        ipython.run_line_magic("load_ext", "fluidcr.notebook")
    except Exception as exc:  # noqa: BLE001 - never break kernel startup
        print("[FluidCR] could not load the notebook extension: %s" % exc)


_load()
